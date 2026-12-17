import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from calibration.assets import DATASET, DATASET_REVISION, assets
from calibration.workload import text_problems
from phase7.study import POLICIES, manifest_sha, sha, write_json
from thinkscale.client import DEFAULT_MODEL, Client


@contextmanager
def process(command: list[str], **options):
    child = subprocess.Popen(command, **options)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=6)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=6)
        if child.stdout is not None:
            child.stdout.close()


def metrics(state: dict, wall_seconds: float) -> dict:
    counts = Counter(event["kind"] for event in state["events"])
    attempts = {attempt["id"]: attempt for attempt in state["attempts"] or []}
    reserved, peak, confirmed = {}, 0, 0
    dispatched = set()
    for event in state["events"]:
        kind, attempt, tokens = event["kind"], event["attempt_id"], event["tokens"]
        if kind == "attempt_reserved":
            if attempt in reserved or tokens != attempts[attempt]["token_bound"]:
                raise RuntimeError("Duplicate or incorrect reservation in live audit")
            reserved[attempt] = tokens
        elif kind == "dispatch_granted":
            if attempt in dispatched or reserved[attempt] != tokens:
                raise RuntimeError("Duplicate or unreserved grant in live audit")
            dispatched.add(attempt)
        elif kind == "attempt_confirmed":
            if tokens > reserved.pop(attempt) or tokens != attempts[attempt]["usage_tokens"]:
                raise RuntimeError("Confirmed usage differs from the attempt receipt or exceeds its reservation")
            confirmed += tokens
        elif kind in {"attempt_conservative", "attempt_released", "inference_expired", "backend_usage_violation"}:
            raise RuntimeError(f"Live comparison had an infrastructure interruption ({kind})")
        exposure = confirmed + sum(reserved.values())
        if exposure > state["token_cap"]:
            raise RuntimeError("Live accounting exceeded the batch cap")
        peak = max(peak, exposure)
    if (
        state["state"] != "complete"
        or reserved
        or state["reserved_tokens"]
        or state["conservative_tokens"]
        or confirmed != state["confirmed_tokens"]
        or state["available_tokens"] != state["token_cap"] - confirmed
        or dispatched != set(attempts)
    ):
        raise RuntimeError("Live accounting disagrees with the terminal snapshot")
    solved_attempts = {attempt["id"] for attempt in attempts.values() if attempt["outcome"] == "pass"}
    started = datetime.fromisoformat(state["events"][0]["created_at"])
    solve_seconds = [
        (datetime.fromisoformat(event["created_at"]) - started).total_seconds()
        for event in state["events"]
        if event["kind"] == "attempt_verified" and event["attempt_id"] in solved_attempts
    ]
    outcomes = Counter(task["outcome"] for task in state["tasks"])
    if outcomes["pass"] != len(solved_attempts) or outcomes["verifier_error"]:
        raise RuntimeError("Live verifier reporting is incomplete")
    return {
        "batch_id": state["id"],
        "policy": state["policy"],
        "policy_version": state.get("policy_version"),
        "token_cap": state["token_cap"],
        "problems": len(state["tasks"]),
        "attempts": len(dispatched),
        "attempted_problems": len({attempts[attempt]["task_id"] for attempt in dispatched}),
        "verified_solves": outcomes["pass"],
        "charged_tokens": confirmed,
        "peak_exposure": peak,
        "highest_ranked_attempt_blocked": counts["admission_blocked"],
        "budget_exhausted_problems": outcomes["budget_exhausted"],
        "wall_seconds": round(wall_seconds, 3),
        "median_solve_seconds": round(statistics.median(solve_seconds), 3) if solve_seconds else None,
    }


def run_live(manifest: dict, bundle: Path, executable: Path, output: Path) -> None:
    if (
        manifest["bundle_sha256"] != sha(bundle.read_bytes())
        or manifest["model"] != DEFAULT_MODEL
        or manifest["dataset"] != {"repo": DATASET, "revision": DATASET_REVISION}
        or set(manifest["policies"]) != set(POLICIES)
    ):
        raise ValueError("The model, scheduler artifact, or dataset does not match the frozen comparison")
    _, dataset = assets()
    records = {problem["unique_id"]: problem for problem in text_problems(dataset)}
    config = manifest["live"]
    tasks = {key: {field: records[key][field] for field in ("problem", "answer")} for key in config["problem_ids"]}
    output.mkdir(parents=True, exist_ok=False)
    coordinator_env = {
        **os.environ,
        "THINKSCALE_HTTP_ADDR": "127.0.0.1:0",
        "THINKSCALE_GRPC_ADDR": "127.0.0.1:0",
        "THINKSCALE_SCHEDULER_BUNDLE": str(bundle.resolve()),
    }
    runs = []
    with ExitStack() as cleanup:
        worker_log = cleanup.enter_context((output / "worker.log").open("x", encoding="utf-8"))
        coordinator_log = cleanup.enter_context((output / "coordinator.log").open("x", encoding="utf-8"))
        coordinator = cleanup.enter_context(process(
            [str(executable.resolve())], env=coordinator_env, stdout=subprocess.PIPE, stderr=coordinator_log, text=True,
        ))
        http = coordinator.stdout.readline().strip().removeprefix("listening ")
        grpc = coordinator.stdout.readline().strip().removeprefix("grpc ")
        if not http.startswith("http://127.0.0.1:") or not grpc.startswith("127.0.0.1:"):
            raise RuntimeError(f"Coordinator failed to start. See {output / 'coordinator.log'}")
        worker = cleanup.enter_context(process(
            [sys.executable, "-m", "thinkscale.worker", "--address", grpc, "--worker-id", "phase7-metal"],
            env={**os.environ, "HF_HUB_OFFLINE": "1"}, stdout=worker_log, stderr=subprocess.STDOUT,
        ))
        client = Client(http)
        prefix = "phase7-" + uuid4().hex
        print("Warming the shared MLX worker", flush=True)
        warmup = client.submit(
            {"phase7-warmup": {"problem": "Compute 2 + 2.", "answer": "4"}},
            batch_id=prefix + "-warmup", token_cap=1200, generation_limit=manifest["generation_limit"],
            inference_slots=1,
        ).wait(timeout=120)
        if warmup["state"] != "complete" or warmup["confirmed_tokens"] <= 0:
            raise RuntimeError("The shared MLX worker did not complete its warm-up")
        for policy in config["policy_order"]:
            if worker.poll() is not None:
                raise RuntimeError(f"MLX worker exited. See {output / 'worker.log'}")
            started = time.monotonic()
            print(f"Running {policy} on {len(tasks)} problems at a {config['token_cap']:,}-token cap", flush=True)
            batch = client.submit(
                tasks, batch_id=f"{prefix}-{policy}", token_cap=config["token_cap"],
                model=manifest["model"], generation_limit=manifest["generation_limit"],
                max_attempts=manifest["max_attempts"], inference_slots=config["inference_slots"], policy=policy,
            )
            state = batch.wait(timeout=300)
            elapsed = time.monotonic() - started
            write_json(output / f"{policy}.json", state)
            if set(task["id"] for task in state["tasks"]) != set(tasks):
                raise RuntimeError("The live run did not use the frozen task cohort")
            if policy != "round_robin" and state.get("policy_version") != manifest["bundle_sha256"]:
                raise RuntimeError("A live batch used a different policy artifact")
            result = metrics(state, elapsed)
            runs.append(result)
            print(f"{policy} verified {result['verified_solves']} in {elapsed:.1f}s using {result['charged_tokens']} tokens",
                  flush=True)
    write_json(output / "summary.json", {
        "comparison_manifest_sha256": manifest_sha(manifest),
        "hardware": {"machine": platform.machine(), "macos": platform.mac_ver()[0],
                     "mlx": version("mlx"), "mlx_lm": version("mlx-lm")},
        "problem_ids": config["problem_ids"], "runs": runs,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the frozen paired Phase 7 benchmark on native MLX.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--coordinator", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not os.environ.get("DATABASE_URL"):
        parser.error("DATABASE_URL is required")
    run_live(json.loads(args.manifest.read_bytes()), args.bundle, args.coordinator, args.output)


if __name__ == "__main__":
    main()
