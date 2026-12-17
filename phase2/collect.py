import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

from calibration.assets import DATASET, DATASET_REVISION, MODEL, MODEL_REVISION, assets
from calibration.run import MLXBackend, TEMPERATURE, TOP_P, collect, hardware, write_json
from calibration.workload import RETRY_FEEDBACK, SYSTEM_PROMPT, check_verifier, parse_expression, text_problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect frozen math traces on Metal.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    args.max_tokens = plan["sampling"]["generation_limit"]
    if (
        plan["dataset"] != {"repo": DATASET, "revision": DATASET_REVISION}
        or plan["model"] != {"repo": MODEL, "revision": MODEL_REVISION}
        or plan["sampling"] != {
            "temperature": TEMPERATURE, "top_p": TOP_P, "generation_limit": args.max_tokens
        }
        or plan["system_prompt"] != SYSTEM_PROMPT
        or plan["retry_feedback"] != RETRY_FEEDBACK
        or plan["replicate"] != 0
        or args.max_tokens < 1
    ):
        raise ValueError("The Phase 2 plan does not match the current model, dataset, and prompts")

    model_path, dataset_path = assets()
    problems = {problem["unique_id"]: problem for problem in text_problems(dataset_path)}
    batches = plan["batches"]
    problem_ids = [problem_id for batch in batches for problem_id in batch["problem_ids"]]
    if len(problem_ids) != len(set(problem_ids)) or set(problem_ids) & set(plan["calibration_problem_ids"]):
        raise ValueError("The Phase 2 plan repeats problems or overlaps calibration")
    references = {problem_id: parse_expression(problems[problem_id]["answer"]) for problem_id in problem_ids}
    if not all(references.values()):
        raise ValueError("The Phase 2 plan contains an ungradable reference")

    metadata = {
        "plan_sha256": hashlib.sha256(plan_bytes).hexdigest(),
        "hardware": hardware(),
        "python": platform.python_version(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
    }
    manifest_path = args.output / "manifest.json"
    args.output.mkdir(parents=True, exist_ok=args.resume)
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if any(previous[key] != value for key, value in metadata.items()):
            raise ValueError("Cannot resume with changed inputs or dependencies")
    else:
        write_json(manifest_path, {"started_at": datetime.now(timezone.utc).isoformat(), **metadata})
    print("Loading Qwen on Metal", flush=True)
    backend = MLXBackend(model_path)
    accounting = backend.check_accounting()
    verifier = check_verifier()
    passed = all(check["passed"] for check in accounting) and all(
        check["actual"] == check["expected"] for check in verifier
    )
    write_json(args.output / "preflight.json", {
        "passed": passed, "device": backend.device, "token_accounting": accounting, "verifier": verifier,
    })
    if not passed:
        return 1
    all_passed = True
    for batch in batches:
        directory = args.output / batch["id"]
        directory.mkdir(exist_ok=args.resume)
        print(f"Collecting {batch['id']}", flush=True)
        summary = collect(
            backend,
            [problems[problem_id] for problem_id in batch["problem_ids"]],
            references, args, directory,
            max_attempts=plan["max_attempts"],
            resume=args.resume,
            progress_outcomes=batch["split"] == "development",
        )
        write_json(directory / "summary.json", summary)
        checks = summary["checks"]
        all_passed &= checks["token_accounting"] and checks["verifier"]
        print(f"Collected {batch['id']} ({len(batch['problem_ids'])} problems)", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
