import argparse
import json
import platform
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

from calibration.assets import DATASET, DATASET_REVISION, MODEL, MODEL_REVISION, assets
from calibration.workload import (
    LEVEL_COUNTS,
    RETRY_FEEDBACK,
    SAMPLE_SEED,
    SYSTEM_PROMPT,
    attempt_seed,
    build_messages,
    check_verifier,
    grade,
    parse_expression,
    sample_problems,
)

MAX_ATTEMPTS = 3
TEMPERATURE = 0.7
TOP_P = 0.95


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def hardware() -> dict:
    profile = subprocess.check_output(
        ["/usr/sbin/system_profiler", "SPHardwareDataType", "-json"], text=True
    )
    info = json.loads(profile)["SPHardwareDataType"][0]
    return {
        "chip": info.get("chip_type"),
        "memory": info.get("physical_memory"),
        "model_identifier": info.get("machine_model"),
        "architecture": platform.machine(),
        "macos": platform.mac_ver()[0],
    }


class MLXBackend:
    def __init__(self, model_path: Path):
        import mlx.core as mx
        from mlx_lm import load, stream_generate
        from mlx_lm.sample_utils import make_sampler

        self.mx = mx
        if not mx.metal.is_available():
            raise RuntimeError("The Mac's Metal GPU is required for this pilot")
        mx.set_default_device(mx.gpu)
        self.device = str(mx.default_device())
        self.model, self.tokenizer = load(str(model_path))
        self.stream_generate = stream_generate
        self.sampler = make_sampler(temp=TEMPERATURE, top_p=TOP_P)

    def tokenize(self, messages: list[dict[str, str]]) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def generate(
        self, tokens: list[int], max_tokens: int, seed: int, *, forced_token: int | None = None
    ) -> dict:
        self.mx.random.seed(seed)
        sampler = self.sampler
        if forced_token is not None:
            # Force the stopping boundary while exercising the real Metal decode path.
            def sampler(logprobs):
                return self.mx.full(logprobs.shape[:-1], forced_token, dtype=self.mx.uint32)

        start = time.perf_counter()
        parts = []
        terminal = None
        for response in self.stream_generate(
            self.model, self.tokenizer, tokens, max_tokens=max_tokens, sampler=sampler
        ):
            parts.append(response.text)
            terminal = response
        elapsed = time.perf_counter() - start
        if terminal is None or terminal.finish_reason not in {"stop", "length"}:
            raise RuntimeError("MLX returned no terminal usage receipt")
        return {
            "candidate": "".join(parts),
            "input_tokens": terminal.prompt_tokens,
            "generated_tokens": terminal.generation_tokens,
            "reserved_tokens": len(tokens) + max_tokens,
            "charged_tokens": terminal.prompt_tokens + terminal.generation_tokens,
            "finish_reason": terminal.finish_reason,
            "inference_seconds": elapsed,
        }

    def check_accounting(self) -> list[dict]:
        tokens = self.tokenize(build_messages("What is 2 + 2?", "no_prior_attempt"))
        eos = min(self.tokenizer.eos_token_ids)
        digit = self.tokenizer.encode("7", add_special_tokens=False)[0]
        fixtures = (
            ("one-token limit", 1, digit, 1, "length"),
            ("four-token limit", 4, digit, 4, "length"),
            ("early EOS is metered", 8, eos, 1, "stop"),
        )
        checks = []
        for name, limit, forced_token, expected_count, expected_reason in fixtures:
            receipt = self.generate(tokens, limit, 0, forced_token=forced_token)
            passed = (
                receipt["input_tokens"] == len(tokens)
                and receipt["generated_tokens"] == expected_count
                and receipt["finish_reason"] == expected_reason
                and receipt["charged_tokens"] <= receipt["reserved_tokens"]
            )
            checks.append({"name": name, "passed": passed, "generation_limit": limit, **receipt})
        return checks


def read_checkpoint(path: Path, problems: list[dict], max_attempts: int, max_tokens: int) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_bytes()
    last_newline = raw.rfind(b"\n") + 1
    rows = [json.loads(line) for line in raw[:last_newline].splitlines()]
    problem_order = iter(problem["unique_id"] for problem in problems)
    problem_id = next(problem_order, None)
    attempt = 1
    prior_outcome = "no_prior_attempt"
    for row in rows:
        if (
            row["problem_id"] != problem_id
            or row["attempt"] != attempt
            or row["prior_outcome"] != prior_outcome
            or row["generation_limit"] != max_tokens
            or not row["accounting_ok"]
        ):
            raise ValueError(f"Unexpected checkpoint row at {row['problem_id']} attempt {row['attempt']}")
        if row["outcome"] in {"pass", "verifier_error"} or attempt == max_attempts:
            problem_id = next(problem_order, None)
            attempt = 1
            prior_outcome = "no_prior_attempt"
        else:
            attempt += 1
            prior_outcome = row["outcome"]
    if last_newline < len(raw):
        # A process can be interrupted midway through writing its final trace row.
        with path.open("r+b") as trace:
            trace.truncate(last_newline)
    return rows


def collect(
    backend, problems, references, args, output: Path, *,
    max_attempts: int = MAX_ATTEMPTS, resume: bool = False, progress_outcomes: bool = True,
) -> dict:
    trace_path = output / "attempts.jsonl"
    attempts = read_checkpoint(trace_path, problems, max_attempts, args.max_tokens) if resume else []
    completed = defaultdict(list)
    for row in attempts:
        completed[row["problem_id"]].append(row)
    mode = "a" if resume else "x"
    with trace_path.open(mode, encoding="utf-8", buffering=1) as trace:
        for index, problem in enumerate(problems, start=1):
            problem_id = problem["unique_id"]
            earlier = completed[problem_id]
            prior_outcome = earlier[-1]["outcome"] if earlier else "no_prior_attempt"
            if prior_outcome in {"pass", "verifier_error"} or len(earlier) == max_attempts:
                continue
            for attempt in range(len(earlier) + 1, max_attempts + 1):
                started = time.perf_counter()
                seed = attempt_seed(problem_id, 0, attempt)
                messages = build_messages(problem["problem"], prior_outcome)
                tokens = backend.tokenize(messages)
                inference_started = time.perf_counter()
                receipt = backend.generate(tokens, args.max_tokens, seed)
                accounting_ok = (
                    receipt["input_tokens"] == len(tokens)
                    and 1 <= receipt["generated_tokens"] <= args.max_tokens
                    and receipt["charged_tokens"] <= receipt["reserved_tokens"]
                )
                verification_started = time.perf_counter()
                outcome, final_answer, error = grade(references[problem_id], receipt["candidate"])
                row = {
                    "problem_id": problem_id,
                    "level": problem["level"],
                    "subject": problem["subject"],
                    "replicate": 0,
                    "attempt": attempt,
                    "seed": seed,
                    "prior_outcome": prior_outcome,
                    "messages": messages,
                    "prepared_input_tokens": len(tokens),
                    "generation_limit": args.max_tokens,
                    **receipt,
                    "accounting_ok": accounting_ok,
                    "outcome": outcome,
                    "final_answer": final_answer,
                    "verifier_error": error,
                    "prepare_seconds": inference_started - started,
                    "verify_seconds": time.perf_counter() - verification_started,
                    "attempt_seconds": time.perf_counter() - started,
                }
                trace.write(json.dumps(row, ensure_ascii=False) + "\n")
                attempts.append(row)
                earlier.append(row)
                if not accounting_ok:
                    raise RuntimeError(f"Token accounting violation for {problem_id}, attempt {attempt}")
                if outcome in {"pass", "verifier_error"}:
                    break
                prior_outcome = outcome
            elapsed = sum(row["attempt_seconds"] for row in earlier)
            detail = f"{problem_id} {outcome} after {attempt} attempt(s)" if progress_outcomes else "recorded"
            print(f"[{index:02}/{len(problems)}] {detail}, {elapsed:.1f}s", flush=True)
    return summarize(attempts, len(problems))


def summarize(attempts: list[dict], problem_count: int) -> dict:
    outcomes = Counter(row["outcome"] for row in attempts)
    solved = Counter(row["attempt"] for row in attempts if row["outcome"] == "pass")
    length_stops = sum(row["finish_reason"] == "length" for row in attempts)
    retry_solves = sum(solved.values()) - solved[1]
    attempt_seconds = statistics.mean(row["attempt_seconds"] for row in attempts)
    gates = {
        "token_accounting": all(row["accounting_ok"] for row in attempts),
        "verifier": outcomes["verifier_error"] == 0,
        "failed_first_attempts_rescued": retry_solves > 0,
        "generation_limit_does_not_dominate": length_stops * 2 < len(attempts),
    }
    return {
        "passed": all(gates.values()),
        "checks": gates,
        "problems": problem_count,
        "attempts": len(attempts),
        "first_attempt_solves": solved[1],
        "retry_solves": retry_solves,
        "solves_by_attempt": dict(solved),
        "total_solves": sum(solved.values()),
        "outcomes": dict(outcomes),
        "length_stops": length_stops,
        "length_stop_rate": length_stops / len(attempts),
        "total_input_tokens": sum(row["input_tokens"] for row in attempts),
        "total_generated_tokens": sum(row["generated_tokens"] for row in attempts),
        "total_charged_tokens": sum(row["charged_tokens"] for row in attempts),
        "mean_attempt_seconds": attempt_seconds,
        "median_attempt_seconds": statistics.median(row["attempt_seconds"] for row in attempts),
        "elapsed_seconds": sum(row["attempt_seconds"] for row in attempts),
        "phase_2_estimated_hours_at_576_attempts": 576 * attempt_seconds / 3600,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the native MLX calibration pilot.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run")
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    model_path, dataset_path = assets()
    problems = sample_problems(dataset_path)
    references = {}
    for problem in problems:
        answer = parse_expression(problem["answer"])
        if not answer:
            raise ValueError(f"Unparseable reference for {problem['unique_id']}: {problem['answer']}")
        references[problem["unique_id"]] = answer
    verifier_checks = check_verifier()
    args.output.mkdir(parents=True, exist_ok=False)
    print("Loading Qwen on Metal", flush=True)
    backend = MLXBackend(model_path)
    write_json(
        args.output / "manifest.json",
        {
            "schema_version": 1,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "hardware": hardware(),
            "device": backend.device,
            "python": platform.python_version(),
            "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
            "dataset": {"repo": DATASET, "revision": DATASET_REVISION, "file": "test.jsonl"},
            "model": {"repo": MODEL, "revision": MODEL_REVISION},
            "sampling": {"temperature": TEMPERATURE, "top_p": TOP_P, "generation_limit": args.max_tokens},
            "system_prompt": SYSTEM_PROMPT,
            "retry_feedback": RETRY_FEEDBACK,
            "sample_seed": SAMPLE_SEED,
            "levels": LEVEL_COUNTS,
            "max_attempts": MAX_ATTEMPTS,
            "problems": [
                {field: problem[field] for field in ("unique_id", "subject", "level")}
                for problem in problems
            ],
        },
    )
    accounting_checks = backend.check_accounting()
    preflight = {
        "token_accounting": accounting_checks,
        "verifier": verifier_checks,
        "parsed_references": len(references),
        "passed": all(check["passed"] for check in accounting_checks)
        and all(check["actual"] == check["expected"] for check in verifier_checks),
    }
    write_json(args.output / "preflight.json", preflight)
    print(f"Preflight {'passed' if preflight['passed'] else 'failed'}", flush=True)
    if not preflight["passed"] or args.preflight_only:
        return 0 if preflight["passed"] else 1
    summary = collect(backend, problems, references, args, args.output)
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
