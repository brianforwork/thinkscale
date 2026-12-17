import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from math_verify.errors import TimeoutException

from calibration.assets import DATASET, DATASET_REVISION, MODEL, MODEL_REVISION, assets
from calibration.workload import (
    LEVEL_COUNTS,
    parse_expression,
    select_problems,
    text_problems,
)

SPLIT_SEED = "thinkscale-phase2"
MAX_ATTEMPTS = 4


def select_batch(available: dict, seed: str, rejected: list[str]) -> list[str]:
    while True:
        chosen = select_problems(list(available.values()), seed)
        unsupported = []
        for problem in chosen:
            try:
                parsed = parse_expression(problem["answer"])
            except (ValueError, TimeoutException):
                parsed = None
            if not parsed:
                unsupported.append(problem["unique_id"])
        if not unsupported:
            break
        for problem_id in unsupported:
            del available[problem_id]
        rejected.extend(unsupported)
    problem_ids = [problem["unique_id"] for problem in chosen]
    for problem_id in problem_ids:
        del available[problem_id]
    return sorted(problem_ids, key=lambda problem_id: hashlib.sha256(f"{seed}:order:{problem_id}".encode()).digest())


def create_plan(calibration_dir: Path, dataset_path: Path) -> dict:
    manifest = json.loads((calibration_dir / "manifest.json").read_text(encoding="utf-8"))
    raw_trace = (calibration_dir / "attempts.jsonl").read_bytes()
    trace = [json.loads(line) for line in raw_trace.splitlines()]
    calibration_ids = {problem["unique_id"] for problem in manifest["problems"]}
    expected_size = sum(LEVEL_COUNTS.values())
    if (
        manifest["model"] != {"repo": MODEL, "revision": MODEL_REVISION}
        or manifest["dataset"]["revision"] != DATASET_REVISION
        or len(calibration_ids) != expected_size
        or {row["problem_id"] for row in trace if row["attempt"] == 1} != calibration_ids
        or any(not row["accounting_ok"] for row in trace)
    ):
        raise ValueError("Expected the complete, reconciled Phase 1 calibration")
    first_pass_cost = sum(row["charged_tokens"] for row in trace if row["attempt"] == 1)
    by_attempt = defaultdict(list)
    for row in trace:
        by_attempt[row["attempt"]].append(row["generated_tokens"])
    counts = [row["generated_tokens"] for row in trace]

    available = {
        problem["unique_id"]: problem
        for problem in text_problems(dataset_path)
        if problem["unique_id"] not in calibration_ids
    }
    batches = []
    rejected = []
    for split, count in (("development", 2), ("heldout", 4)):
        for index in range(1, count + 1):
            batch_id = f"{split}-{index}"
            # Use a seeded mixed order for round-robin, independent of level and outcome.
            ordered = select_batch(available, f"{SPLIT_SEED}:{batch_id}", rejected)
            batches.append(
                {
                    "id": batch_id,
                    "split": split,
                    "problem_ids": ordered,
                }
            )
    return {
        "schema_version": 1,
        "dataset": {"repo": DATASET, "revision": DATASET_REVISION},
        "model": {"repo": MODEL, "revision": MODEL_REVISION},
        "split_seed": SPLIT_SEED,
        "levels_per_batch": LEVEL_COUNTS,
        "max_attempts": MAX_ATTEMPTS,
        "sampling": manifest["sampling"],
        "system_prompt": manifest["system_prompt"],
        "retry_feedback": manifest["retry_feedback"],
        "replicate": 0,
        "primary_cap": first_pass_cost,
        "token_caps": [3 * first_pass_cost // 4, first_pass_cost, 3 * first_pass_cost // 2],
        "cost_priors": {
            "by_attempt": {
                str(attempt): {"generated_tokens": sum(values), "observations": len(values)}
                for attempt, values in sorted(by_attempt.items())
            },
            "pooled": {"generated_tokens": sum(counts), "observations": len(counts)},
            "calibration_trace_sha256": hashlib.sha256(raw_trace).hexdigest(),
        },
        "calibration_problem_ids": sorted(calibration_ids),
        "excluded_ungradable_reference_ids": rejected,
        "batches": batches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Freeze Phase 2 batches and token caps.")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, dataset_path = assets()
    plan = create_plan(args.calibration, dataset_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(plan, output, indent=2, ensure_ascii=False)
        output.write("\n")
    print(f"Froze {len(plan['batches'])} batches and caps {plan['token_caps']} in {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
