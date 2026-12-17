import argparse
import hashlib
import json
import platform
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import sklearn

from phase2.replay import POLICIES, Attempt, hindsight_upper_bound, load_batch, replay
from phase6.model import ADAPTIVE_POLICIES, Estimate, Features, Observation, fit, predict, rank_ready


@dataclass(frozen=True)
class Batch:
    id: str
    trace_hash: str
    tracks: dict[str, list[Attempt]]

    def observations(self) -> list[Observation]:
        return [
            Observation(
                Features(index + 1, attempt.input_tokens, track[index - 1].outcome if index else "no_prior_attempt"),
                None if attempt.outcome == "verifier_error" else attempt.outcome == "pass",
                attempt.charged_tokens - attempt.input_tokens,
            )
            for track in self.tracks.values()
            for index, attempt in enumerate(track)
        ]


def read_development(plan: dict, plan_bytes: bytes, collection: Path) -> list[Batch]:
    manifest = json.loads((collection / "manifest.json").read_text())
    if manifest["plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest():
        raise ValueError("Collection manifest does not match the plan")
    batches = []
    for batch in plan["batches"]:
        if batch["split"] != "development":
            continue
        key = batch["id"]
        raw = (collection / key / "attempts.jsonl").read_bytes()
        tracks = load_batch(raw, batch["problem_ids"], plan["max_attempts"], plan["sampling"]["generation_limit"])
        batches.append(Batch(key, hashlib.sha256(raw).hexdigest(), tracks))
    return batches


def check_partitions(batches: list[Batch], frozen: dict) -> None:
    excluded = {key for batch in frozen["batches"] if batch["split"] == "heldout" for key in batch["problem_ids"]}
    excluded.update(frozen["calibration_problem_ids"])
    keys = [key for batch in batches for key in batch.tracks]
    if len(keys) != len(set(keys)) or excluded.intersection(keys) or len({b.id for b in batches}) != len(batches):
        raise ValueError("Development problems overlap an existing split or another development batch")


def measure(pairs: list[tuple[Observation, Estimate]]) -> dict:
    graded = [(row, pred) for row, pred in pairs if row.passed is not None]
    reliability = []
    for index in range(5):
        group = [(row, pred) for row, pred in graded if min(4, int(pred.pass_probability * 5)) == index]
        if group:
            reliability.append({
                "range": [index / 5, (index + 1) / 5], "count": len(group),
                "mean_prediction": sum(p.pass_probability for _, p in group) / len(group),
                "pass_rate": sum(row.passed for row, _ in group) / len(group),
            })
    return {
        "attempts": len(pairs),
        "graded_attempts": len(graded),
        "passes": sum(row.passed for row, _ in graded),
        "brier": sum((pred.pass_probability - row.passed) ** 2 for row, pred in graded) / len(graded) if graded else None,
        "generated_token_mae": sum(abs(pred.generated_tokens - row.generated_tokens) for row, pred in pairs) / len(pairs)
        if pairs else None,
        "reliability": reliability,
    }


def run_experiment(batches: list[Batch], plan: dict, output: Path) -> dict:
    if len(batches) < 2:
        raise ValueError("At least two independent development batches are required")
    samples = {batch.id: batch.observations() for batch in batches}
    metrics = {}
    curves = {}
    runs = []
    output.mkdir(parents=True, exist_ok=False)
    with (output / "replay-events.jsonl").open("x") as stream:
        for fold, batch in enumerate(batches):
            training = [other for other in batches if other.id != batch.id]
            evaluated = samples[batch.id]
            # Use the same evaluation batches at each training size, with whole batches of problem groups.
            for size in range(1, len(training) + 1):
                selected = (training[fold:] + training[:fold])[:size]
                rows = [row for subset in selected for row in samples[subset.id]]
                bundle = fit(rows, plan)
                n = sum(len(subset.tracks) for subset in selected)
                curves.setdefault(n, []).extend((row, predict(bundle, row.features, "learned")) for row in evaluated)
            for policy in ("attempt_aware", "heuristic", "learned"):
                metrics.setdefault(policy, []).extend((row, predict(bundle, row.features, policy)) for row in evaluated)
            for cap in plan["token_caps"]:
                ceiling = hindsight_upper_bound(batch.tracks, cap)
                for policy in POLICIES + ADAPTIVE_POLICIES:
                    def rank(ready):
                        return rank_ready(bundle, policy, ready)

                    totals, events = replay(
                        batch.tracks, cap, policy, plan["cost_priors"],
                        rank=rank if policy in ADAPTIVE_POLICIES else None,
                    )
                    if totals["verified_solves"] > ceiling:
                        raise RuntimeError("Replay exceeded the hindsight upper bound")
                    runs.append({"batch": batch.id, **totals, "hindsight_upper_bound": ceiling})
                    for event in events:
                        stream.write(json.dumps({"batch": batch.id, "token_cap": cap, "policy": policy, **event}) + "\n")
    full_training = [row for batch in batches for row in samples[batch.id]]
    support = Counter((row.features.number, row.features.previous_outcome, row.passed) for row in full_training)
    subgroups = sorted({(attempt, outcome) for attempt, outcome, _ in support})
    summary = {
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": version("numpy"), "scipy": version("scipy")},
        "development_problems": sum(len(batch.tracks) for batch in batches),
        "batches": [{"id": batch.id, "trace_sha256": batch.trace_hash, "training_batches":
                     [other.id for other in batches if other is not batch]} for batch in batches],
        "primary_cap": plan["primary_cap"],
        "training_evidence": [
            {"attempt": attempt, "previous_outcome": outcome, "passes": support[attempt, outcome, True],
             "failures": support[attempt, outcome, False], "verifier_errors": support[attempt, outcome, None]}
            for attempt, outcome in subgroups
        ],
        "predictive_validation": {
            policy: {"all": measure(pairs), "retries": measure([pair for pair in pairs if pair[0].features.number > 1])}
            for policy, pairs in metrics.items()
        },
        "learning_curve": {
            n: {"all": measure(pairs), "retries": measure([pair for pair in pairs if pair[0].features.number > 1])}
            for n, pairs in sorted(curves.items())
        },
        "replay_totals": {
            cap: {
                policy: {
                    metric: sum(run[metric] for run in runs if run["policy"] == policy and run["token_cap"] == cap)
                    for metric in ("verified_solves", "charged_tokens", "attempted_problems", "highest_ranked_attempt_blocked")
                }
                for policy in POLICIES + ADAPTIVE_POLICIES
            }
            for cap in plan["token_caps"]
        },
        "replay_runs": runs,
    }
    for name, data in (("summary", summary), ("scheduler", fit(full_training, plan))):
        (output / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare adaptive scheduling policies on development traces.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--expansion-plan", type=Path, action="append", default=[])
    parser.add_argument("--expansion-collection", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.expansion_plan) != len(args.expansion_collection):
        parser.error("Pass a collection for each expansion plan")
    plan_bytes = args.plan.read_bytes()
    base = json.loads(plan_bytes)
    batches = read_development(base, plan_bytes, args.collection)
    for extra_plan, extra_collection in zip(args.expansion_plan, args.expansion_collection):
        extra_bytes = extra_plan.read_bytes()
        extra = json.loads(extra_bytes)
        if (
            extra["source_plan_sha256"] != hashlib.sha256(plan_bytes).hexdigest()
            or any(extra[key] != base[key] for key in (
                "dataset", "model", "sampling", "max_attempts", "token_caps", "primary_cap",
                "replicate", "system_prompt", "retry_feedback",
            ))
            or any(batch["split"] != "development" for batch in extra["batches"])
        ):
            raise ValueError("Expansion changes frozen settings or contains evaluation data")
        batches += read_development(extra, extra_bytes, extra_collection)
    check_partitions(batches, base)
    summary = run_experiment(batches, base, args.output)
    print(f"Validated {len(batches)} batches, {summary['development_problems']} problems and "
          f"{len(summary['replay_runs'])} matched-cap replays in {args.output}")


if __name__ == "__main__":
    main()
