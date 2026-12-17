import argparse
import hashlib
import heapq
import json
import math
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

POLICIES = ("round_robin", "cheapest_first")
OUTCOMES = {"pass", "incorrect", "unparseable", "verifier_error"}


@dataclass(frozen=True)
class Attempt:
    input_tokens: int
    reserved_tokens: int
    charged_tokens: int
    outcome: str
    prepare_us: int
    inference_us: int
    verify_us: int


@dataclass(frozen=True)
class ReadyAttempt:
    problem_id: str
    number: int
    input_tokens: int
    reserved_tokens: int
    ready_at: int
    batch_order: int
    previous_outcome: str = "no_prior_attempt"


def duration_us(value: float) -> int:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid recorded duration: {value}")
    return round(value * 1_000_000)


def load_batch(raw: bytes, problem_ids: list[str], max_attempts: int, max_tokens: int) -> dict:
    """Accept only complete, ordered traces matching the frozen batch."""
    if len(problem_ids) != len(set(problem_ids)):
        raise ValueError("Repeated problem in batch")
    if not raw.endswith(b"\n"):
        raise ValueError("Incomplete trace file")
    tracks = defaultdict(list)
    plan_order = iter(problem_ids)
    expected_problem = next(plan_order, None)
    prior_outcome = "no_prior_attempt"
    for line in raw.splitlines():
        row = json.loads(line)
        problem_id = row["problem_id"]
        if (
            problem_id != expected_problem
            or row["attempt"] != len(tracks[problem_id]) + 1
            or row["prior_outcome"] != prior_outcome
            or row["replicate"] != 0
            or row["outcome"] not in OUTCOMES
        ):
            raise ValueError(f"Unexpected attempt {problem_id} #{row['attempt']}")
        input_tokens = row["prepared_input_tokens"]
        if (
            not row["accounting_ok"]
            or not 0 < row["input_tokens"] == input_tokens
            or row["generation_limit"] != max_tokens
            or not 0 < row["generated_tokens"] <= max_tokens
            or row["charged_tokens"] != input_tokens + row["generated_tokens"]
            or row["reserved_tokens"] != input_tokens + max_tokens
        ):
            raise ValueError(f"Invalid token receipt for {problem_id} #{row['attempt']}")
        tracks[problem_id].append(
            Attempt(
                input_tokens,
                row["reserved_tokens"],
                row["charged_tokens"],
                row["outcome"],
                duration_us(row["prepare_seconds"]),
                duration_us(row["inference_seconds"]),
                duration_us(row["verify_seconds"]),
            )
        )
        prior_outcome = row["outcome"]
        if prior_outcome in {"pass", "verifier_error"} or row["attempt"] == max_attempts:
            expected_problem = next(plan_order, None)
            prior_outcome = "no_prior_attempt"
    if expected_problem is not None:
        raise ValueError(f"Missing attempts for {expected_problem}")
    return dict(tracks)


def expected_cost(ready: ReadyAttempt, priors: dict) -> Fraction:
    group = priors["by_attempt"].get(str(ready.number), priors["pooled"])
    return ready.input_tokens + Fraction(group["generated_tokens"], group["observations"])


def rank_ready(ready: list[ReadyAttempt], policy: str, priors: dict) -> list[ReadyAttempt]:
    if policy == "round_robin":
        return sorted(ready, key=lambda item: (item.number, item.batch_order))
    if policy == "cheapest_first":
        return sorted(
            ready, key=lambda item: (expected_cost(item, priors), item.ready_at, item.batch_order)
        )
    raise ValueError(f"Unknown policy: {policy}")


def replay(
    tracks: dict[str, list[Attempt]], token_cap: int, policy: str, priors: dict,
    *, rank: Callable[[list[ReadyAttempt]], list[ReadyAttempt]] | None = None,
) -> tuple[dict, list[dict]]:
    """Replay one inference slot and independently timed preparation and verification."""
    now = charged = reserved = peak_exposure = blocked = dispatched = 0
    batch_order = {problem_id: index for index, problem_id in enumerate(tracks)}
    attempt_index = dict.fromkeys(tracks, 0)
    pending: list[tuple[int, str, int, str]] = []
    ready: dict[str, ReadyAttempt] = {}
    attempted: set[str] = set()
    solved: set[str] = set()
    events: list[dict] = []

    def enqueue(problem_id: str) -> None:
        index = attempt_index[problem_id]
        attempt = tracks[problem_id][index]
        ready[problem_id] = ReadyAttempt(
            problem_id, index + 1, attempt.input_tokens, attempt.reserved_tokens,
            now, batch_order[problem_id],
            tracks[problem_id][index - 1].outcome if index else "no_prior_attempt",
        )

    def schedule(problem_id: str, stage: str, delay: int) -> None:
        heapq.heappush(pending, (now + delay, stage, batch_order[problem_id], problem_id))

    def record(kind: str, problem_id: str, **details) -> None:
        nonlocal peak_exposure
        exposure = charged + reserved
        if not 0 <= charged <= exposure <= token_cap:
            raise RuntimeError("Replay ledger exceeded its token cap")
        peak_exposure = max(peak_exposure, exposure)
        events.append({
            "at_us": now, "event": kind, "problem_id": problem_id,
            "attempt": attempt_index[problem_id] + 1,
            "charged_tokens": charged, "reserved_tokens": reserved, **details,
        })

    # All first prompts are prepared at batch start. Retry preparation follows the recorded verdict.
    for problem_id in tracks:
        enqueue(problem_id)

    while ready or pending:
        while pending and pending[0][0] == now:
            _, stage, _, problem_id = heapq.heappop(pending)
            index = attempt_index[problem_id]
            attempt = tracks[problem_id][index]
            if stage == "settle":
                reserved -= attempt.reserved_tokens
                charged += attempt.charged_tokens
                record("settled", problem_id, receipt_tokens=attempt.charged_tokens)
                schedule(problem_id, "verify", attempt.verify_us)
            elif stage == "verify":
                record("verified", problem_id, outcome=attempt.outcome)
                if attempt.outcome == "pass":
                    solved.add(problem_id)
                elif index + 1 < len(tracks[problem_id]):
                    attempt_index[problem_id] += 1
                    schedule(problem_id, "prepared", tracks[problem_id][index + 1].prepare_us)
            else:
                enqueue(problem_id)
        if reserved == 0 and ready:
            ranked = rank(list(ready.values())) if rank is not None else rank_ready(list(ready.values()), policy, priors)
            available = token_cap - charged
            choice = next((item for item in ranked if item.reserved_tokens <= available), None)
            if ranked[0].reserved_tokens > available:
                blocked += 1
            if choice is not None:
                problem_id = choice.problem_id
                reserved += choice.reserved_tokens
                attempted.add(problem_id)
                dispatched += 1
                del ready[problem_id]
                record("dispatched", problem_id, attempt_bound=choice.reserved_tokens)
                attempt = tracks[problem_id][attempt_index[problem_id]]
                schedule(problem_id, "settle", max(1, attempt.inference_us))
        if not pending:
            break
        now = pending[0][0]

    metrics = {
        "policy": policy,
        "token_cap": token_cap,
        "verified_solves": len(solved),
        "charged_tokens": charged,
        "attempts": dispatched,
        "attempted_problems": len(attempted),
        "unspent_tokens": token_cap - charged,
        "highest_ranked_attempt_blocked": blocked,
        "peak_exposure": peak_exposure,
        "simulated_elapsed_us": now,
    }
    return metrics, events


def hindsight_upper_bound(tracks: dict[str, list[Attempt]], cap: int) -> int:
    """Buy the cheapest successful prefixes using actual receipts and future outcomes."""
    success_costs = []
    for attempts in tracks.values():
        cost = 0
        for attempt in attempts:
            cost += attempt.charged_tokens
            if attempt.outcome == "pass":
                success_costs.append(cost)
                break
    solved = spent = 0
    for cost in sorted(success_costs):
        if spent + cost > cap:
            break
        spent += cost
        solved += 1
    return solved


def compare_policies(runs: list[dict]) -> list[dict]:
    batches = defaultdict(dict)
    for run in runs:
        key = (run["split"], run["token_cap"], run["batch"])
        batches[key][run["policy"]] = run
    comparisons = defaultdict(list)
    for (split, cap, batch), pair in sorted(batches.items()):
        baseline = pair["round_robin"]
        cheapest = pair["cheapest_first"]
        if baseline["trace_sha256"] != cheapest["trace_sha256"]:
            raise ValueError(f"Policies used different traces for {batch}")
        comparisons[split, cap].append({
            "batch": batch,
            "round_robin_solves": baseline["verified_solves"],
            "cheapest_first_solves": cheapest["verified_solves"],
            "round_robin_charged_tokens": baseline["charged_tokens"],
            "cheapest_first_charged_tokens": cheapest["charged_tokens"],
            "hindsight_upper_bound": baseline["hindsight_upper_bound"],
        })
    results = []
    for (split, cap), pairs in sorted(comparisons.items()):
        fields = (
            "round_robin_solves", "cheapest_first_solves", "round_robin_charged_tokens",
            "cheapest_first_charged_tokens", "hindsight_upper_bound",
        )
        totals = {field: sum(pair[field] for pair in pairs) for field in fields}
        results.append({"split": split, "token_cap_per_batch": cap, **totals, "paired_batches": pairs})
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay frozen trace batches at matched token caps.")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("development", "heldout", "both"), default="both")
    args = parser.parse_args()
    plan_bytes = args.plan.read_bytes()
    plan = json.loads(plan_bytes)
    plan_hash = hashlib.sha256(plan_bytes).hexdigest()
    manifest = json.loads((args.collection / "manifest.json").read_text(encoding="utf-8"))
    if manifest["plan_sha256"] != plan_hash:
        raise ValueError("Collection manifest does not match the frozen plan")
    loaded = []
    for batch in plan["batches"]:
        if args.split not in {"both", batch["split"]}:
            continue
        trace_path = args.collection / batch["id"] / "attempts.jsonl"
        raw = trace_path.read_bytes()
        tracks = load_batch(raw, batch["problem_ids"], plan["max_attempts"], plan["sampling"]["generation_limit"])
        loaded.append((batch, tracks, hashlib.sha256(raw).hexdigest()))

    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    with (args.output / "events.jsonl").open("x", encoding="utf-8") as stream:
        for batch, tracks, trace_hash in loaded:
            for cap in plan["token_caps"]:
                upper_bound = hindsight_upper_bound(tracks, cap)
                for policy in POLICIES:
                    metrics, events = replay(tracks, cap, policy, plan["cost_priors"])
                    if metrics["verified_solves"] > upper_bound:
                        raise RuntimeError("Replay exceeded the hindsight upper bound")
                    prefix = {"batch": batch["id"], "split": batch["split"]}
                    summaries.append({
                        **prefix, "trace_sha256": trace_hash, **metrics,
                        "hindsight_upper_bound": upper_bound,
                    })
                    for event in events:
                        stream.write(json.dumps({
                            **prefix, "policy": policy, "token_cap": cap, **event
                        }) + "\n")

    report = {
        "schema_version": 1,
        "plan_sha256": plan_hash,
        "primary_cap": plan["primary_cap"],
        "comparisons": compare_policies(summaries),
        "runs": summaries,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(summaries)} policy runs to {args.output / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
