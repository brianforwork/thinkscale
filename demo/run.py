import argparse
import json
import os
import subprocess
import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

import grpc

from benchmarks.check import REFERENCE, verify_replay
from phase7.live import process
from phase8.demo import audit_cap, request, wait_until, write
from thinkscale import Client
from thinkscale.rpc import worker_pb2 as pb
from thinkscale.rpc import worker_pb2_grpc as rpc

FIXTURE_MODEL = "thinkscale-fixture"
SHORT_MATH = {"problem": "What is 2 + 2?", "answer": "4"}


def start_coordinator(stack: ExitStack, executable: Path, output: Path, artifact: Path | None = None):
    env = {**os.environ, "THINKSCALE_HTTP_ADDR": "127.0.0.1:0", "THINKSCALE_GRPC_ADDR": "127.0.0.1:0",
           "THINKSCALE_SCHEDULER_BUNDLE": str(artifact.resolve()) if artifact else ""}
    log = stack.enter_context((output / "coordinator.log").open("x", encoding="utf-8"))
    child = stack.enter_context(process(
        [str(executable.resolve())], env=env, stdout=subprocess.PIPE, stderr=log, text=True,
    ))
    http = child.stdout.readline().strip().removeprefix("listening ")
    grpc_address = child.stdout.readline().strip().removeprefix("grpc ")
    if not http.startswith("http://127.0.0.1:") or not grpc_address.startswith("127.0.0.1:"):
        raise RuntimeError(f"Coordinator failed to start. See {output / 'coordinator.log'}")
    return Client(http), grpc_address


def start_worker(stack: ExitStack, grpc_address: str, output: Path, name: str, backend_url: str | None = None):
    command = [sys.executable, "-m", "thinkscale.worker", "--address", grpc_address, "--worker-id", name]
    if backend_url:
        command.extend(("--model", FIXTURE_MODEL, "--backend-url", backend_url))
    log = stack.enter_context((output / f"{name}.log").open("x", encoding="utf-8"))
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    env.pop("THINKSCALE_BACKEND_URL", None)
    env.pop("THINKSCALE_BACKEND_TOKEN", None)
    return stack.enter_context(process(command, env=env, stdout=log, stderr=subprocess.STDOUT))


def require_verified(state: dict) -> None:
    audit_cap(state)
    if state["state"] != "complete" or any(task["state"] != "verified" for task in state["tasks"]):
        raise RuntimeError(f"A math task did not verify: {state['tasks']}")


def ranked_batch(client: Client, prefix: str, output: Path) -> dict:
    long_math = {"problem": ("Solve this independently and explain your reasoning clearly. " * 3) + SHORT_MATH["problem"],
                 "answer": "4"}
    batch = client.submit({"long": long_math, "short": SHORT_MATH}, batch_id=prefix + "-ranked",
                          model=FIXTURE_MODEL, token_cap=2200, policy="learned", inference_slots=1)
    state = batch.wait(timeout=45)
    require_verified(state)
    attempts = {attempt["id"]: attempt for attempt in state["attempts"]}
    choices = [event for event in state["events"] if event["kind"] == "attempt_ranked"]
    if len(choices) != 2 or attempts[choices[0]["attempt_id"]]["task_id"] != "short":
        raise RuntimeError(f"The learned portfolio did not admit the cheaper short task first: {choices}")
    first = choices[0]
    prediction = first["details"]
    write(output / "ranked-batch.json", state)
    print(f"Learned admission picked short first. Predicted pass probability {prediction['pass_probability']:.3f}, "
          f"expected {prediction['expected_tokens']:.1f} tokens, reserved {first['tokens']}.", flush=True)
    return {"first_task": "short", "predictions": prediction, "reserved_tokens": first["tokens"]}


def worker_loss(stack: ExitStack, client: Client, grpc_address: str, fixture: str, worker, prefix: str, output: Path):
    request(f"{fixture}/arm", {})
    batch = client.submit({"four": SHORT_MATH}, batch_id=prefix + "-worker-loss", model=FIXTURE_MODEL,
                          token_cap=1000, generation_limit=500, max_attempts=1)
    accepted = wait_until(lambda: request(f"{fixture}/status"), lambda status: status["accepted"] is not None)["accepted"]
    before = batch.snapshot()
    audit_cap(before)
    assert before["reserved_tokens"] == 600 and before["available_tokens"] == 400
    worker.kill()
    worker.wait(timeout=6)
    start_worker(stack, grpc_address, output, "replacement", fixture)
    print("Killed the worker after backend acceptance. Waiting for its 45-second lease.", flush=True)
    expired = wait_until(batch.snapshot, lambda state: state["conservative_tokens"] == 600, timeout=70)
    audit_cap(expired)
    assert expired["available_tokens"] == 400 and expired["reserved_tokens"] == 0
    request(f"{fixture}/release", {})
    receipt = wait_until(lambda: request(f"{fixture}/status"), lambda status: status["receipt"] is not None)["receipt"]
    assert receipt["dispatch_lease"] == accepted
    with grpc.insecure_channel(grpc_address) as channel:
        client_api = rpc.WorkerProtocolStub(channel)
        lease = pb.Lease(**receipt["dispatch_lease"])
        for _ in range(2):
            client_api.ReportUsage(pb.UsageReceipt(dispatch_lease=lease, input_tokens=receipt["input_tokens"],
                                                   generated_tokens=receipt["generated_tokens"]), timeout=5)
        try:
            client_api.CompleteWork(pb.Completion(lease=lease, candidate=receipt["candidate"]), timeout=5)
        except grpc.RpcError as error:
            if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                raise
        else:
            raise RuntimeError("An expired worker lease posted a result")
    final = batch.snapshot()
    audit_cap(final)
    assert final["available_tokens"] == 750 and final["confirmed_tokens"] == 250
    assert sum(event["kind"] == "attempt_confirmed" for event in final["events"]) == 1
    replacement = client.submit({"four": SHORT_MATH}, batch_id=prefix + "-replacement", model=FIXTURE_MODEL,
                                token_cap=1000, generation_limit=500, max_attempts=1).wait(timeout=35)
    require_verified(replacement)
    write(output / "worker-loss.json", {"before": before, "expired": expired, "final": final, "replacement": replacement})
    print("Worker loss held the available balance at 400. A duplicate late receipt released 350 exactly once.", flush=True)
    return {"available_after_kill": expired["available_tokens"], "available_after_receipt": final["available_tokens"],
            "confirmed_tokens": final["confirmed_tokens"], "replacement_verified": True}


def demo(executable: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    replay = verify_replay(output / "replay")
    metrics = json.loads((REFERENCE / "training-evaluation.json").read_bytes())
    print(f"Reproduced {len(replay['runs'])} held-out runs. "
          f"Learned Brier {metrics['metrics']['learned']['brier']:.3f}, "
          f"generated-token MAE {metrics['metrics']['learned']['generated_token_mae']:.1f}.", flush=True)
    artifact = output / "fixture-scheduler.json"
    coefficients = json.loads((REFERENCE / "scheduler.json").read_bytes())
    coefficients["model"] = FIXTURE_MODEL
    write(artifact, coefficients)
    with ExitStack() as stack:
        client, grpc_address = start_coordinator(stack, executable, output, artifact)
        fixture_log = stack.enter_context((output / "fixture.log").open("x", encoding="utf-8"))
        fixture = stack.enter_context(process(
            [sys.executable, "-m", "phase8.fixture", "--host", "127.0.0.1", "--port", "0"],
            stdout=subprocess.PIPE, stderr=fixture_log, text=True,
        ))
        fixture_url = fixture.stdout.readline().strip().removeprefix("backend ")
        if not fixture_url.startswith("http://127.0.0.1:"):
            raise RuntimeError(f"Fixture did not start. See {output / 'fixture.log'}")
        worker = start_worker(stack, grpc_address, output, "origin", fixture_url)
        prefix = f"release-{uuid.uuid4().hex[:12]}"
        ranking = ranked_batch(client, prefix, output)
        recovery = worker_loss(stack, client, grpc_address, fixture_url, worker, prefix, output)
    write(output / "summary.json", {"replay_runs": len(replay["runs"]), "development_evaluation": metrics,
                                    "ranked_admission": ranking, "recovery": recovery})


def native_smoke(executable: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        client, grpc_address = start_coordinator(stack, executable, output)
        start_worker(stack, grpc_address, output, "native-mlx")
        state = client.submit({"product": {"problem": "Compute 7 times 8.", "answer": "56"}},
                              token_cap=1300, max_attempts=2).wait(timeout=120)
        require_verified(state)
        write(output / "mlx-batch.json", state)
    print(f"Native MLX verified the Qwen answer using {state['confirmed_tokens']} of {state['token_cap']} tokens.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the thinkscale release demo or native MLX smoke test.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--coordinator", type=Path, default=Path(".go-cache/bin/thinkscale-coordinator"))
    parser.add_argument("--mlx", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("DATABASE_URL"):
        parser.error("DATABASE_URL is required. Use the disposable database from the quickstart.")
    if args.mlx:
        native_smoke(args.coordinator, args.output)
    else:
        demo(args.coordinator, args.output)


if __name__ == "__main__":
    main()
