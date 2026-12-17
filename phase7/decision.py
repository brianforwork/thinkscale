import argparse
import json
from pathlib import Path

from phase7.study import ADAPTIVE, BASELINES, POLICIES, manifest_sha, write_json


def evaluate(manifest: dict, replay: dict, live: dict) -> dict:
    digest = manifest_sha(manifest)
    if replay["comparison_manifest_sha256"] != digest or live["comparison_manifest_sha256"] != digest:
        raise ValueError("Replay and live results must use the same frozen comparison")
    live_runs = {run["policy"]: run for run in live["runs"]}
    if (
        len(live["runs"]) != len(POLICIES)
        or set(live_runs) != set(POLICIES)
        or live["problem_ids"] != manifest["live"]["problem_ids"]
        or any(run["token_cap"] != manifest["live"]["token_cap"] for run in live_runs.values())
    ):
        raise ValueError("Live runs do not match the frozen policy and task cohorts")
    replay_caps = replay["token_caps"]
    if set(replay_caps) != {str(cap) for cap in manifest["token_caps"]}:
        raise ValueError("Replay does not cover the frozen token caps")
    primary = replay_caps[str(manifest["primary_cap"])]
    candidates = {}
    for policy in ADAPTIVE:
        cap_wins = [
            int(cap) for cap, result in replay_caps.items()
            if all(result["paired_solves"][policy][baseline]["total_difference"] > 0 for baseline in BASELINES)
        ]
        beats_primary_with_uncertainty = all(
            primary["paired_solves"][policy][baseline]["bootstrap_95_percent_total"][0] > 0
            for baseline in BASELINES
        )
        live_differences = {
            baseline: {
                key: round(live_runs[policy][key] - live_runs[baseline][key], 3)
                for key in ("verified_solves", "charged_tokens", "attempted_problems", "wall_seconds")
            }
            for baseline in BASELINES
        }
        live_support = all(difference["verified_solves"] >= 0 for difference in live_differences.values())
        candidates[policy] = {
            "caps_beating_both_baselines": sorted(cap_wins),
            "primary_95_percent_intervals_above_zero": beats_primary_with_uncertainty,
            "live_no_fewer_solves": live_support,
            "live_differences": live_differences,
            "passes_release_rule": (
                manifest["primary_cap"] in cap_wins and len(cap_wins) >= 2 and
                beats_primary_with_uncertainty and live_support
            ),
        }
    qualified = [policy for policy in ADAPTIVE if candidates[policy]["passes_release_rule"]]
    recommendation = max(
        qualified, key=lambda policy: primary["policies"][policy]["verified_solves"], default="round_robin"
    )
    return {"comparison_manifest_sha256": digest, "promotion_rule": manifest["promotion_rule"],
            "recommended_default": recommendation, "candidates": candidates}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the Phase 7 default-policy release rule.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, replay, live = (json.loads(path.read_bytes()) for path in (args.manifest, args.replay, args.live))
    report = evaluate(manifest, replay, live)
    write_json(args.output, report)
    print(f"Default recommendation: {report['recommended_default']}")


if __name__ == "__main__":
    main()
