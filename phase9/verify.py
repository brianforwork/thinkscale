import argparse
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from uuid import uuid4

from calibration.assets import assets
from calibration.workload import build_messages
from phase8.demo import audit_cap, request, wait_until, write
from thinkscale.backend_vllm import VLLMBackend
from thinkscale.client import DEFAULT_MODEL, Client

COMPOSE = ["docker", "compose", "-p", "thinkscale-phase9", "-f", "deploy/phase9/kafka.yaml"]


@contextmanager
def process(args, **kwargs):
    child = subprocess.Popen(args, **kwargs)
    try:
        yield child
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=8)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        if child.stdout is not None:
            child.stdout.close()


def preflight(url: str) -> list[dict]:
    backend = VLLMBackend(url, DEFAULT_MODEL)
    prompt = backend.tokenize(build_messages("Compute 7 times 8.", "no_prior_attempt"))
    model_dir, _ = assets()
    eos = json.loads((model_dir / "config.json").read_bytes())["eos_token_id"]
    if isinstance(eos, list):
        eos = eos[0]
    digit, = backend._call("/tokenize", prompt="7", add_special_tokens=False)["tokens"]
    cases = (("one_token_limit", 1, digit, 1, "length"), ("four_token_limit", 4, digit, 4, "length"),
             ("early_eos", 8, eos, 1, "stop"))
    completed = []
    for label, limit, token, generated, reason in cases:
        result = backend.complete(prompt, limit, seed=0, allowed_token=token)
        if (
            result["backend_contract_violation"] or result["input_tokens"] != len(prompt)
            or result["generated_tokens"] != generated or result["finish_reason"] != reason
        ):
            raise RuntimeError(f"{label} failed against the real vLLM endpoint: {result}")
        completed.append({"check": label, "prepared_input_tokens": len(prompt), "generation_limit": limit, **result})
    return completed


def submit(client: Client, batch_id: str) -> dict:
    batch = client.submit({"product": {"problem": "Compute 7 times 8.", "answer": "56"}},
                          batch_id=batch_id, backend="vllm", token_cap=3300, max_attempts=3)
    state = batch.wait(timeout=120)
    audit_cap(state)
    if state["backend"] != "vllm" or state["state"] != "complete" or state["tasks"][0]["state"] != "verified":
        raise RuntimeError(f"vLLM failed to verify the math batch: {state['tasks']}")
    for attempt in state["attempts"]:
        if (attempt["backend_input_tokens"] != attempt["input_tokens"]
                or not 0 <= attempt["backend_generated_tokens"] <= attempt["generation_limit"]):
            raise RuntimeError("vLLM receipt did not match the frozen reservation")
    return state


def export(stream: Path, batch_id: str) -> str:
    return subprocess.check_output([str(stream), "-mode", "export", "-batch", batch_id], text=True)


def traces_match(data: str, state: dict) -> bool:
    records = [json.loads(line) for line in data.splitlines()]
    event_ids = {record["event_id"] for record in records}
    expected = [event["id"] for event in state["events"]]
    return len(event_ids) == len(records) and [record["data"]["sequence"] for record in records] == expected


def verify(args) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    url = args.vllm_url.rstrip("/")
    checks = preflight(url)
    write(args.output / "preflight.json", {
        "server": request(f"{url}/version"), "model": DEFAULT_MODEL,
        "platform": platform.platform(), "checks": checks,
    })
    print("Real vLLM endpoint passed the one-token, four-token, and early-EOS probes", flush=True)
    env = {**os.environ, "THINKSCALE_HTTP_ADDR": "127.0.0.1:0", "THINKSCALE_GRPC_ADDR": "127.0.0.1:0"}
    prefix = f"phase9-{uuid4().hex[:12]}"
    with ExitStack() as cleanup:
        coordinator_log = cleanup.enter_context((args.output / "coordinator.log").open("x"))
        coordinator = cleanup.enter_context(process(
            [str(args.coordinator.resolve())], env=env, stdout=subprocess.PIPE, stderr=coordinator_log, text=True,
        ))
        http = coordinator.stdout.readline().strip().removeprefix("listening ")
        grpc = coordinator.stdout.readline().strip().removeprefix("grpc ")
        if not http.startswith("http://127.0.0.1:") or not grpc.startswith("127.0.0.1:"):
            raise RuntimeError(f"Coordinator did not start. See {args.output / 'coordinator.log'}")
        worker_log = cleanup.enter_context((args.output / "worker.log").open("x"))
        cleanup.enter_context(process(
            [sys.executable, "-m", "thinkscale.worker", "--address", grpc, "--backend", "vllm", "--backend-url", url],
            stdout=worker_log, stderr=subprocess.STDOUT,
        ))
        client = Client(http)
        first = submit(client, prefix + "-online")
        write(args.output / "vllm-batch.json", first)
        print(f"vLLM worker verified the live batch using {first['confirmed_tokens']} tokens", flush=True)
        if args.vllm_only:
            return

        stream = args.stream.resolve()
        relay_path = args.output / "relay.log"
        relay_log = cleanup.enter_context(relay_path.open("x"))
        consumer_log = cleanup.enter_context((args.output / "consumer.log").open("x"))
        cleanup.enter_context(process([str(stream), "-mode", "relay"], stdout=relay_log, stderr=subprocess.STDOUT))
        cleanup.enter_context(process([str(stream), "-mode", "consume", "-group", prefix],
                                      stdout=consumer_log, stderr=subprocess.STDOUT))
        wait_until(lambda: export(stream, first["id"]), lambda data: traces_match(data, first), timeout=35)
        stopped = time.monotonic()
        subprocess.run([*COMPOSE, "stop", "--timeout", "4", "kafka"], check=True)
        try:
            offline = submit(client, prefix + "-offline")
            write(args.output / "kafka-outage-batch.json", offline)
            assert export(stream, offline["id"]) == ""
            wait_until(relay_path.read_text, lambda log: "event relay: publish event" in log, timeout=20)
            print(f"Batch completed with Kafka stopped; {len(offline['events'])} committed events await delivery", flush=True)
        finally:
            subprocess.run([*COMPOSE, "start", "kafka"], check=True)
        starting = time.monotonic()
        recovered = wait_until(lambda: export(stream, offline["id"]), lambda data: traces_match(data, offline), timeout=50)
        replay_events = [json.loads(line)["data"] for line in recovered.splitlines()]
        audit_cap({**offline, "events": [{
            "kind": event["event"], "attempt_id": event.get("attempt_id"), "tokens": event["event_tokens"],
        } for event in replay_events]})
        (args.output / "recovered-traces.jsonl").write_text(recovered)
        write(args.output / "summary.json", {
            "online_batch": first["id"], "online_tokens": first["confirmed_tokens"],
            "offline_batch": offline["id"], "offline_tokens": offline["confirmed_tokens"],
            "offline_committed_events": len(offline["events"]), "trace_records_after_restart": len(recovered.splitlines()),
            "seconds_from_stop_to_start": round(starting - stopped, 3),
            "seconds_from_start_to_drain": round(time.monotonic() - starting, 3),
        })
        print(f"Kafka recovered and exported {len(recovered.splitlines())} ordered trace records", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify vLLM accounting and the PostgreSQL-to-Kafka outbox.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8092")
    parser.add_argument("--coordinator", type=Path, default=Path(".go-cache/bin/thinkscale-coordinator"))
    parser.add_argument("--stream", type=Path, default=Path(".go-cache/bin/thinkscale-eventstream"))
    parser.add_argument("--vllm-only", action="store_true")
    args = parser.parse_args()
    if not os.environ.get("DATABASE_URL"):
        parser.error("Set DATABASE_URL for a disposable Phase 9 test database")
    if not args.vllm_only and not os.environ.get("KAFKA_BROKERS"):
        parser.error("Set KAFKA_BROKERS for the outbox test")
    verify(args)


if __name__ == "__main__":
    main()
