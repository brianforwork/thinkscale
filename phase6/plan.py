import argparse
import hashlib
import json
from pathlib import Path

from calibration.assets import assets
from calibration.workload import text_problems
from phase2.plan import select_batch


def expansion_plan(frozen_bytes: bytes, dataset_path: Path, previous: list[dict] | None = None) -> dict:
    frozen = json.loads(frozen_bytes)
    source = hashlib.sha256(frozen_bytes).hexdigest()
    frozen_ids = {key for batch in frozen["batches"] for key in batch["problem_ids"]}
    rejected = list(frozen["excluded_ungradable_reference_ids"])
    excluded = frozen_ids | set(frozen["calibration_problem_ids"])
    next_index = sum(batch["split"] == "development" for batch in frozen["batches"]) + 1
    for plan in previous or []:
        if plan["source_plan_sha256"] != source:
            raise ValueError("Earlier expansion does not use the same frozen plan")
        for batch in plan["batches"]:
            if batch["id"] != f"development-{next_index}" or batch["split"] != "development":
                raise ValueError("Supply earlier expansion plans in collection order")
            if excluded.intersection(batch["problem_ids"]):
                raise ValueError("Earlier expansion overlaps an existing batch")
            excluded.update(batch["problem_ids"])
            next_index += 1
        rejected = list(dict.fromkeys(rejected + plan["excluded_ungradable_reference_ids"]))
    excluded.update(rejected)
    available = {p["unique_id"]: p for p in text_problems(dataset_path) if p["unique_id"] not in excluded}
    plan = {**frozen, "batches": [], "excluded_ungradable_reference_ids": rejected, "source_plan_sha256": source}
    for index in range(next_index, next_index + 2):
        batch_id = f"development-{index}"
        problem_ids = select_batch(available, f"thinkscale-phase6:{batch_id}", rejected)
        plan["batches"].append({"id": batch_id, "split": "development", "problem_ids": problem_ids})
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze 48 additional development problems for Phase 6.")
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--after", type=Path, action="append", default=[], help="Earlier expansion plans in order.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    _, dataset = assets()
    plan = expansion_plan(args.frozen_plan.read_bytes(), dataset, [json.loads(path.read_bytes()) for path in args.after])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(f"Froze 48 additional development problems in {args.output}")


if __name__ == "__main__":
    main()
