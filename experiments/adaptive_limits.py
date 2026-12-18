"""Compare two generation-limit policies on a fresh, budgeted MLX batch."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Collection
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

from calibration.assets import DATASET, DATASET_REVISION, MODEL, MODEL_REVISION, assets
from calibration.run import MLXBackend, TEMPERATURE, TOP_P, hardware, write_json
from calibration.workload import (
    SYSTEM_PROMPT, attempt_seed, build_messages, check_verifier, grade, parse_expression, text_problems,
)
from phase2.plan import select_batch

POLICIES = ("fixed_768", "adaptive_512_768")
SAMPLE = "thinkscale-adaptive-limits-eval-1"
SHORT_LIMIT = 512
LONG_LIMIT = 768


Proposal = Callable[[dict, int], tuple[int, float]]


def freeze_batch(dataset_path: Path, frozen_plan: Path, expansions: list[Path], *,
                 sample: str = SAMPLE, prior_problem_ids: Collection[str] = ()):
    raw = frozen_plan.read_bytes()
    frozen = json.loads(raw)
    dataset = {"repo": DATASET, "revision": DATASET_REVISION}
    model = {"repo": MODEL, "revision": MODEL_REVISION}
    if frozen["dataset"] != dataset or frozen["model"] != model:
        raise ValueError("Expected the existing Qwen and MATH-500 calibration plan")
    source = hashlib.sha256(raw).hexdigest()
    used = set(frozen["calibration_problem_ids"])
    used.update(prior_problem_ids)
    rejected = set(frozen["excluded_ungradable_reference_ids"])
    for path in [frozen_plan, *expansions]:
        plan = frozen if path == frozen_plan else json.loads(path.read_bytes())
        if path != frozen_plan and plan.get("source_plan_sha256") != source:
            raise ValueError(f"Expansion does not match the frozen plan: {path}")
        used.update(problem for batch in plan["batches"] for problem in batch["problem_ids"])
        rejected.update(plan["excluded_ungradable_reference_ids"])
    excluded = used | rejected
    problems = {p["unique_id"]: p for p in text_problems(dataset_path) if p["unique_id"] not in excluded}
    ids = select_batch(problems.copy(), sample, [])
    cohort = [problems[problem] for problem in ids]
    manifest = {
        "dataset": dataset, "model": model, "sample_seed": sample,
        "excluded_previously_used_problems": len(used), "problem_ids": ids,
        "source_plan_sha256": source,
        "expansion_plan_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in expansions],
        "batch_token_cap": frozen["primary_cap"], "max_attempts_per_problem": 1, "inference_slots": 1,
        "system_prompt": SYSTEM_PROMPT, "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "replicate": 0},
        "policies": {"fixed_768": "768", "adaptive_512_768": "512 for levels 1–3 and 768 for levels 4–5 with a 512 fallback"},
    }
    return cohort, manifest


def record(stream, row: dict) -> None:
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


def dispatch(backend, policy, problem, prompt_tokens, reference, available, events, *, propose: Proposal | None = None):
    problem_id, level = problem["unique_id"], problem["level"]
    input_tokens = len(prompt_tokens)
    score = None
    if policy == "fixed_768":
        preferred, candidates = LONG_LIMIT, (LONG_LIMIT,)
    elif policy == "adaptive_512_768":
        preferred = LONG_LIMIT if level >= 4 else SHORT_LIMIT
        if propose is not None:
            prepared = {name: problem[name] for name in ("level", "subject", "problem")}
            preferred, score = propose(prepared, input_tokens)
        if preferred not in {SHORT_LIMIT, LONG_LIMIT}:
            raise ValueError(f"Unexpected proposed generation limit {preferred}")
        candidates = (LONG_LIMIT, SHORT_LIMIT) if preferred == LONG_LIMIT else (SHORT_LIMIT,)
    else:
        raise ValueError(f"Unknown policy {policy}")
    limit = next((candidate for candidate in candidates if input_tokens + candidate <= available), None)
    decision = {"problem_id": problem_id, "level": level, "available_before": available,
                "input_tokens": input_tokens, "generation_limit": limit, "preferred_generation_limit": preferred}
    if score is not None:
        decision["predicted_need_768"] = score
    if limit is None:
        record(events, {"event": "blocked", **decision})
        return {**decision, "outcome": "budget_blocked", "charged_tokens": 0}

    reserved = input_tokens + limit
    seed = attempt_seed(problem_id, 0, 1)
    record(events, {"event": "reserved", **decision, "seed": seed, "reserved_tokens": reserved,
                    "available_after": available - reserved})
    receipt = backend.generate(prompt_tokens, limit, seed)
    charged = receipt["charged_tokens"]
    if (receipt["input_tokens"] != input_tokens or not 1 <= receipt["generated_tokens"] <= limit
        or charged != input_tokens + receipt["generated_tokens"] or receipt["reserved_tokens"] != reserved):
        raise RuntimeError(f"Invalid MLX usage receipt for {problem_id} at {limit}")
    outcome, answer, error = grade(reference, receipt["candidate"])
    if error:
        raise RuntimeError(f"Math-Verify failed for {problem_id}: {error}")
    settled = {**decision, **receipt, "seed": seed, "outcome": outcome,
               "answer": answer, "available_after": available - charged}
    record(events, {"event": "settled", **settled})
    return settled


def summarize(rows, cap):
    outcomes = Counter(row["outcome"] for row in rows)
    limits = Counter(row["generation_limit"] for row in rows if row["generation_limit"] is not None)
    charged = sum(row["charged_tokens"] for row in rows)
    if charged > cap:
        raise RuntimeError("The settled usage exceeded the shared cap")
    return {
        "verified_solves": outcomes["pass"], "charged_tokens": charged, "available_tokens": cap - charged,
        "admitted_attempts": sum(limits.values()), "budget_blocked": outcomes["budget_blocked"],
        "dispatched_by_generation_limit": dict(limits),
        "length_stops": sum(row.get("finish_reason") == "length" for row in rows),
        "prompt_tokens": sum(row["input_tokens"] for row in rows if row["generation_limit"] is not None),
        "generated_tokens": sum(row.get("generated_tokens", 0) for row in rows),
        "long_limit_fallbacks": sum(row["preferred_generation_limit"] == LONG_LIMIT and row["generation_limit"] == SHORT_LIMIT
                                    for row in rows),
    }


def compare(backend, cohort, cap, output, *, propose: Proposal | None = None):
    available = dict.fromkeys(POLICIES, cap)
    rows = {policy: [] for policy in POLICIES}
    with ExitStack() as stack:
        events = {policy: stack.enter_context((output / f"{policy}.jsonl").open("x")) for policy in POLICIES}
        for index, problem in enumerate(cohort, start=1):
            prompt_tokens = backend.tokenize(build_messages(problem["problem"], "no_prior_attempt"))
            reference = parse_expression(problem["answer"])
            order = POLICIES if index % 2 else reversed(POLICIES)
            for policy in order:
                row = dispatch(backend, policy, problem, prompt_tokens, reference, available[policy], events[policy],
                               propose=propose)
                rows[policy].append(row)
                available[policy] -= row["charged_tokens"]
                print(f"[{index:02}/{len(cohort)}] {policy} {row['generation_limit']} {row['outcome']}, "
                      f"charged {row['charged_tokens']}, available {available[policy]}", flush=True)
    fixed, adaptive = ([row["problem_id"] for row in rows[policy] if row["outcome"] == "pass"] for policy in POLICIES)
    return {
        "batch_token_cap": cap, "problems": len(cohort),
        "policies": {policy: summarize(rows[policy], cap) for policy in POLICIES},
        "solved_by_both": len(set(fixed) & set(adaptive)),
        "fixed_only": [problem for problem in fixed if problem not in adaptive],
        "adaptive_only": [problem for problem in adaptive if problem not in fixed],
    }


def run_comparison(model_path: Path, cohort, manifest, output: Path, *, propose: Proposal | None = None):
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {**manifest, "hardware": hardware(),
               "packages": {name: version(name) for name in ("mlx", "mlx-lm", "math-verify")}})
    backend = MLXBackend(model_path)
    accounting, verifier = backend.check_accounting(), check_verifier()
    if not all(check["passed"] for check in accounting) or any(row["expected"] != row["actual"] for row in verifier):
        raise RuntimeError("MLX accounting or Math-Verify preflight failed")
    write_json(output / "preflight.json", {"device": backend.device, "accounting": accounting, "verifier": verifier})
    result = compare(backend, cohort, manifest["batch_token_cap"], output, propose=propose)
    write_json(output / "summary.json", result)
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--expansion-plan", type=Path, action="append", required=True)
    args = parser.parse_args()
    model_path, dataset_path = assets()
    cohort, manifest = freeze_batch(dataset_path, args.frozen_plan, args.expansion_plan)
    run_comparison(model_path, cohort, manifest, args.output)


if __name__ == "__main__":
    main()
