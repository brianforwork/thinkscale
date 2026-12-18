"""Build labels for whether a first attempt needs the 768-token limit."""

import argparse
import json
from pathlib import Path

from calibration.assets import assets
from calibration.run import MLXBackend
from calibration.workload import attempt_seed, build_messages, grade, parse_expression, text_problems
from experiments.adaptive_limits import LONG_LIMIT, SHORT_LIMIT, record


def read_rows(path: Path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def training_runs(collections: list[Path], pilot: Path, previous: Path):
    historical = {}
    for collection in collections:
        for path in sorted(collection.glob("development-*/attempts.jsonl")):
            for row in read_rows(path):
                if row["attempt"] != 1:
                    continue
                problem_id = row["problem_id"]
                if problem_id in historical or not row["accounting_ok"] or row["generation_limit"] != LONG_LIMIT:
                    raise ValueError(f"Unexpected development receipt for {problem_id}")
                historical[problem_id] = path.parent.name, row
    paired = {row["problem_id"]: row for path in pilot.glob(f"block-*/{SHORT_LIMIT}/attempts.jsonl")
              for row in read_rows(path)}
    for row in read_rows(previous / "fixed_768.jsonl"):
        if row["event"] == "settled":
            problem_id = row["problem_id"]
            if problem_id in historical or row["generation_limit"] != LONG_LIMIT:
                raise ValueError(f"Unexpected prior evaluation receipt for {problem_id}")
            historical[problem_id] = "difficulty-evaluation", row
    for row in read_rows(previous / "adaptive_512_768.jsonl"):
        if row["event"] == "settled" and row["generation_limit"] == SHORT_LIMIT:
            paired[row["problem_id"]] = row
    if not historical or not paired:
        raise ValueError("Expected the completed development collections and both prior experiments")
    return historical, paired


def needs_replay(historical: dict, paired: dict) -> bool:
    return (historical["outcome"] == "pass" and historical["generated_tokens"] >= SHORT_LIMIT
            and historical["problem_id"] not in paired)


def collect_labels(backend, historical, paired, problems, output):
    with output.open("x", encoding="utf-8") as stream:
        for problem_id, (batch, long) in historical.items():
            problem = problems[problem_id]
            short = paired.get(problem_id)
            if needs_replay(long, paired):
                reference = parse_expression(problem["answer"])
                tokens = backend.tokenize(build_messages(problem["problem"], "no_prior_attempt"))
                receipt = backend.generate(tokens, SHORT_LIMIT, long["seed"])
                outcome, _, error = grade(reference, receipt["candidate"])
                if error or len(tokens) != receipt["input_tokens"] or receipt["reserved_tokens"] != len(tokens) + SHORT_LIMIT:
                    raise RuntimeError(f"Invalid short replay for {problem_id}: {error}")
                short = {**receipt, "outcome": outcome, "generation_limit": SHORT_LIMIT, "seed": long["seed"]}
                print(f"512-token replay {problem_id}: {outcome}", flush=True)

            if long["seed"] != attempt_seed(problem_id, 0, 1) or long["outcome"] == "verifier_error":
                raise ValueError(f"Invalid first-attempt provenance for {problem_id}")
            if short and (short["seed"] != long["seed"] or short["input_tokens"] != long["input_tokens"]
                          or short["generation_limit"] != SHORT_LIMIT or not 1 <= short["generated_tokens"] <= SHORT_LIMIT
                          or short["charged_tokens"] != short["input_tokens"] + short["generated_tokens"]
                          or short["outcome"] == "verifier_error"):
                raise ValueError(f"Short and long receipts do not match for {problem_id}")
            short_outcome = short["outcome"] if short else None
            if short_outcome is None and long["outcome"] == "pass":
                # The matched seed and prompt reach EOS before either limit can stop them.
                short_outcome = "pass"
            record(stream, {"problem_id": problem_id, "batch": batch, "input_tokens": long["input_tokens"],
                            "fixed_768_outcome": long["outcome"], "fixed_512_outcome": short_outcome,
                            "needed_768": long["outcome"] == "pass" and short_outcome != "pass",
                            "source": "matched_512" if short else "early_stop_or_unsolved_at_768"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-collection", type=Path, action="append", required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    historical, paired = training_runs(args.development_collection, args.pilot, args.previous)
    replays = sum(needs_replay(long, paired) for _, long in historical.values())
    print(f"Assembling {len(historical)} first-attempt labels, with {replays} new 512-token MLX replays", flush=True)
    model_path, dataset_path = assets()
    backend = MLXBackend(model_path)
    if not all(check["passed"] for check in backend.check_accounting()):
        raise RuntimeError("MLX accounting preflight failed")
    problems = {problem["unique_id"]: problem for problem in text_problems(dataset_path)}
    collect_labels(backend, historical, paired, problems, args.output)


if __name__ == "__main__":
    main()
