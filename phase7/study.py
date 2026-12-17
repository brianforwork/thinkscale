import argparse
import hashlib
import json
import math
from functools import partial
from itertools import product
from pathlib import Path

from phase2.replay import hindsight_upper_bound, load_batch, replay
from phase6.model import rank_ready

BASELINES = ("round_robin", "cheapest_first")
ADAPTIVE = ("heuristic", "learned")
POLICIES = BASELINES + ADAPTIVE


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read_inputs(plan_path: Path, bundle_path: Path) -> tuple[bytes, bytes, dict]:
    plan_bytes = plan_path.read_bytes()
    bundle_bytes = bundle_path.read_bytes()
    plan, bundle = json.loads(plan_bytes), json.loads(bundle_bytes)
    model = f"{plan['model']['repo']}@{plan['model']['revision']}"
    if (
        bundle["model"] != model
        or bundle["workload"] != "math"
        or bundle["generation_limit"] != plan["sampling"]["generation_limit"]
        or bundle["max_attempts"] != plan["max_attempts"]
        or bundle["cheapest_first"] != plan["cost_priors"]
    ):
        raise ValueError("The scheduler bundle and frozen trace plan describe different workloads")
    return plan_bytes, bundle_bytes, plan


def freeze(plan_path: Path, bundle_path: Path, collection: Path) -> dict:
    plan_bytes, bundle_bytes, plan = read_inputs(plan_path, bundle_path)
    source = json.loads((collection / "manifest.json").read_bytes())
    if source["plan_sha256"] != sha(plan_bytes):
        raise ValueError("The trace collection does not match the original frozen plan")
    heldout = [batch for batch in plan["batches"] if batch["split"] == "heldout"]
    problem_ids = [key for batch in heldout for key in batch["problem_ids"]]
    if sorted(len(batch["problem_ids"]) for batch in heldout) != [24] * 4 or len(set(problem_ids)) != 96:
        raise ValueError("The evaluation needs the original four disjoint 24-problem held-out batches")
    training_ids = {key for batch in plan["batches"] if batch["split"] != "heldout" for key in batch["problem_ids"]}
    if set(problem_ids) & (training_ids | set(plan["calibration_problem_ids"])):
        raise ValueError("The held-out batch IDs overlap the source development or calibration data")
    live_ids = [key for batch in heldout for key in batch["problem_ids"][:2]]
    return {
        "schema_version": 1,
        "plan_sha256": sha(plan_bytes),
        "bundle_sha256": sha(bundle_bytes),
        "model": json.loads(bundle_bytes)["model"],
        "dataset": plan["dataset"],
        "generation_limit": plan["sampling"]["generation_limit"],
        "max_attempts": plan["max_attempts"],
        "policies": POLICIES,
        "token_caps": plan["token_caps"],
        "primary_cap": plan["primary_cap"],
        "heldout_batches": [
            {**batch, "trace_sha256": sha((collection / batch["id"] / "attempts.jsonl").read_bytes())}
            for batch in heldout
        ],
        "live": {
            "problem_ids": live_ids,
            "selection": "first two IDs in each Phase 2 batch's frozen order",
            "token_cap": plan["primary_cap"] * len(live_ids) // 24,
            "policy_order": sorted(POLICIES, key=lambda policy: sha(f"thinkscale-phase7:{policy}".encode())),
            "inference_slots": 1,
        },
        "promotion_rule": (
            "One adaptive policy must gain solves over both baselines at the primary and at least one other "
            "cap. Both primary-cap paired 95% bootstrap intervals must lie above zero. "
            "The live comparison must show no fewer solves than either baseline."
        ),
    }


def paired_difference(deltas: list[int]) -> dict:
    # Enumerate every ordered bootstrap resample of the four paired batches.
    n = len(deltas)
    replicates = sorted(map(sum, product(deltas, repeat=n)))
    return {
        "batch_differences": deltas,
        "total_difference": sum(deltas),
        "winning_batches": sum(delta > 0 for delta in deltas),
        "tied_batches": deltas.count(0),
        "losing_batches": sum(delta < 0 for delta in deltas),
        "bootstrap_95_percent_total": [
            replicates[math.ceil(p * len(replicates)) - 1] for p in (0.025, 0.975)
        ],
    }


def replay_study(manifest: dict, plan_path: Path, bundle_path: Path, collection: Path, output: Path) -> dict:
    if manifest != json.loads(json.dumps(freeze(plan_path, bundle_path, collection))):
        raise ValueError("The evaluation inputs differ from the frozen Phase 7 manifest")
    bundle = json.loads(bundle_path.read_bytes())
    loaded = {}
    for batch in manifest["heldout_batches"]:
        raw = (collection / batch["id"] / "attempts.jsonl").read_bytes()
        if sha(raw) != batch["trace_sha256"]:
            raise ValueError("A held-out trace changed after the manifest was frozen")
        loaded[batch["id"]] = load_batch(raw, batch["problem_ids"], manifest["max_attempts"], manifest["generation_limit"])
    output.mkdir(parents=True, exist_ok=False)
    totals = {}
    runs = []
    with (output / "events.jsonl").open("x", encoding="utf-8") as events_file:
        for cap in manifest["token_caps"]:
            by_policy = {policy: [] for policy in manifest["policies"]}
            for batch_id, tracks in loaded.items():
                ceiling = hindsight_upper_bound(tracks, cap)
                for policy, group in by_policy.items():
                    metrics, events = run_policy(tracks, cap, policy, bundle)
                    if metrics["verified_solves"] > ceiling or metrics["peak_exposure"] > cap:
                        raise RuntimeError("A replay exceeded a benchmark bound")
                    run = {"batch": batch_id, "hindsight_upper_bound": ceiling, **metrics}
                    group.append(run)
                    runs.append(run)
                    for event in events:
                        events_file.write(json.dumps({"batch": batch_id, "policy": policy, "token_cap": cap, **event}) + "\n")
            totals[cap] = {
                "hindsight_upper_bound": sum(run["hindsight_upper_bound"] for run in by_policy[BASELINES[0]]),
                "policies": {
                    policy: {
                        field: sum(run[field] for run in results)
                        for field in ("verified_solves", "charged_tokens", "attempts", "attempted_problems",
                                      "highest_ranked_attempt_blocked")
                    }
                    for policy, results in by_policy.items()
                },
                "paired_solves": {
                    policy: {
                        baseline: paired_difference([a["verified_solves"] - b["verified_solves"]
                                                     for a, b in zip(by_policy[policy], by_policy[baseline], strict=True)])
                        for baseline in BASELINES
                    }
                    for policy in ADAPTIVE
                },
            }
    full = {key: value for tracks in loaded.values() for key, value in tracks.items()}
    subset = {key: full[key] for key in manifest["live"]["problem_ids"]}
    summary = {
        "comparison_manifest_sha256": manifest_sha(manifest),
        "heldout_problems": len(full),
        "token_caps": totals,
        "runs": runs,
        "live_subset_replay": {policy: run_policy(subset, manifest["live"]["token_cap"], policy, bundle)[0]
                               for policy in manifest["policies"]},
    }
    write_json(output / "summary.json", summary)
    return summary


def run_policy(tracks: dict, cap: int, policy: str, bundle: dict) -> tuple[dict, list[dict]]:
    rank = partial(rank_ready, bundle, policy) if policy in ADAPTIVE else None
    return replay(tracks, cap, policy, bundle["cheapest_first"], rank=rank)


def manifest_sha(manifest: dict) -> str:
    return sha(json.dumps(manifest, sort_keys=True).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze or replay the Phase 7 scheduling comparison.")
    parser.add_argument("action", choices=("freeze", "replay"))
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        manifest = freeze(args.plan, args.bundle, args.collection)
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.manifest, manifest)
        print(f"Froze 96 replay problems and 8 live problems in {args.manifest}")
        return
    if args.output is None:
        parser.error("replay requires --output")
    manifest = json.loads(args.manifest.read_bytes())
    result = replay_study(manifest, args.plan, args.bundle, args.collection, args.output)
    print(f"Saved {len(result['runs'])} matched-cap held-out runs in {args.output}")


if __name__ == "__main__":
    main()
