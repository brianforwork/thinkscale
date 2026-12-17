import argparse
import json
import queue
import re
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Thread
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

import grpc

from thinkscale import Client
from thinkscale.rpc import worker_pb2 as pb
from thinkscale.rpc import worker_pb2_grpc as rpc


def request(url: str, payload: dict | None = None) -> dict:
    body = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url, data=body, headers={"Content-Type": "application/json"}), timeout=3) as result:
        return json.load(result)


def wait_until(read, condition, *, timeout: float = 20):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = read()
            if condition(last):
                return last
        except (URLError, HTTPError, TimeoutError) as error:
            last = error
        time.sleep(0.4)
    raise RuntimeError(f"Timed out waiting for the expected state: {last}")


@contextmanager
def port_forward(kube: list[str], service: str, *ports: int):
    proc = subprocess.Popen(
        [*kube, "port-forward", f"service/{service}", *(f":{port}" for port in ports)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    lines = queue.Queue()

    def collect() -> None:
        for line in proc.stdout:
            lines.put(line.strip())
        lines.put(None)

    worker = Thread(target=collect, daemon=True)
    worker.start()
    try:
        local = {}
        deadline = time.monotonic() + 15
        while len(local) != len(ports):
            try:
                line = lines.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty as error:
                raise RuntimeError(f"Port forwarding for {service} timed out") from error
            if line is None:
                raise RuntimeError(f"Port forwarding for {service} exited")
            match = re.fullmatch(r"Forwarding from 127\.0\.0\.1:(\d+) -> (\d+)", line)
            if match:
                local[int(match[2])] = f"127.0.0.1:{match[1]}"
        yield [local[port] for port in ports]
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        worker.join(timeout=5)
        proc.stdout.close()


def metric(prometheus: str, name: str) -> float | None:
    result = request(f"{prometheus}/api/v1/query?{urlencode({'query': name})}")
    samples = result["data"]["result"]
    return float(samples[0]["value"][1]) if samples else None


def write(path: Path, data: dict) -> None:
    with path.open("x") as file:
        json.dump(data, file, indent=2, sort_keys=True)
        file.write("\n")


def trace_spans(jaeger: str, trace_id: str) -> list[dict]:
    data = request(f"{jaeger}/api/traces/{trace_id}")["data"]
    return data[0]["spans"] if data else []


def tags(items: list[dict]) -> dict:
    return {item["key"]: item["value"] for item in items}


def correlated_fault(spans: list[dict], attempt_id: str, pod: str) -> bool:
    def relevant(name: str):
        return [s for s in spans if s["operationName"] == name and
                tags(s.get("tags", [])).get("thinkscale.attempt.id") == attempt_id]

    dispatched = any(
        tags(s["tags"]).get("thinkscale.dispatch.granted") is True
        and tags(s["tags"]).get("thinkscale.worker.id") == pod for s in relevant("inference.dispatch")
    )
    lost = any(
        fields.get("event") == "worker.lease_expired"
        and fields.get("thinkscale.attempt.id") == attempt_id and fields.get("thinkscale.worker.id") == pod
        for span in spans if span["operationName"] == "inference.recovery"
        for fields in (tags(log["fields"]) for log in span.get("logs", []))
    )
    settled = any(
        int(tags(s["tags"]).get("thinkscale.token.reported", -1)) == 250 for s in relevant("usage.settlement")
    )
    return dispatched and lost and settled and any(s["operationName"] == "batch.admission" for s in spans)


def audit_cap(state: dict) -> None:
    reserved, conservative, confirmed = {}, {}, 0
    for event in state["events"]:
        kind, key, tokens = event["kind"], event["attempt_id"], event["tokens"]
        if kind == "attempt_reserved":
            assert key not in reserved
            reserved[key] = tokens
        elif kind == "attempt_conservative":
            assert reserved.pop(key) == tokens
            conservative[key] = tokens
        elif kind == "attempt_confirmed":
            bound = reserved.pop(key) if key in reserved else conservative.pop(key)
            assert 0 <= tokens <= bound
            confirmed += tokens
        elif kind == "attempt_released":
            assert reserved.pop(key) == tokens
        assert confirmed + sum(reserved.values()) + sum(conservative.values()) <= state["token_cap"]
    assert sum(reserved.values()) == state["reserved_tokens"]
    assert sum(conservative.values()) == state["conservative_tokens"]
    assert confirmed == state["confirmed_tokens"]
    assert confirmed + sum(reserved.values()) + sum(conservative.values()) + state["available_tokens"] == state["token_cap"]


def verify_cluster(kube: list[str], output: Path) -> None:
    with ExitStack() as cleanup:
        http, grpc_address = cleanup.enter_context(port_forward(kube, "coordinator", 8080, 50051))
        (fixture_host,) = cleanup.enter_context(port_forward(kube, "fixture", 8091))
        (prom_host,) = cleanup.enter_context(port_forward(kube, "prometheus", 9090))
        (jaeger_host,) = cleanup.enter_context(port_forward(kube, "jaeger", 16686))
        fixture, prom, jaeger = (f"http://{host}" for host in (fixture_host, prom_host, jaeger_host))
        client = Client(f"http://{http}")
        prefix = f"phase8-{uuid4().hex[:12]}"
        input_data = {"four": {"problem": "What is 2 + 2?", "answer": "4"}}

        def fixture_batch(label: str):
            return client.submit(input_data, batch_id=f"{prefix}-{label}", model="thinkscale-fixture",
                                 token_cap=1000, generation_limit=500, max_attempts=1)

        normal = fixture_batch("normal").wait(timeout=35)
        audit_cap(normal)
        assert normal["state"] == "complete" and normal["tasks"][0]["state"] == "verified"
        assert normal["confirmed_tokens"] == 250
        normal_trace = wait_until(lambda: trace_spans(jaeger, normal["trace_id"]), lambda spans:
                                  {"batch.admission", "inference.dispatch", "work.verify", "usage.settlement"}
                                  <= {span["operationName"] for span in spans})
        write(output / "normal.json", normal)
        write(output / "normal-trace.json", {"spans": normal_trace})
        print("Deployed batch completed with admission, dispatch, verification, and settlement trace", flush=True)

        queued = client.submit(input_data, batch_id=f"{prefix}-queued", token_cap=1000, model="phase8-no-worker")
        queue_peak = wait_until(lambda: metric(prom, "thinkscale_queue_depth"), lambda value: value is not None and value >= 1)
        queued.cancel_task("four")
        recovery_before = wait_until(lambda: metric(prom, "thinkscale_recovery_delay_seconds_count"),
                                     lambda value: value is not None)

        request(f"{fixture}/arm", {})
        fault = fixture_batch("fault")
        accepted = wait_until(lambda: request(f"{fixture}/status"), lambda status: status["accepted"] is not None)["accepted"]
        pod = accepted["worker_id"]
        before = fault.snapshot()
        audit_cap(before)
        assert before["reserved_tokens"] == 600 and before["available_tokens"] == 400
        assert wait_until(lambda: metric(prom, "thinkscale_outstanding_reserved_tokens"), lambda value: value == 600) == 600
        subprocess.run([*kube, "delete", "pod", pod, "--wait=true", "--timeout=20s"], check=True)
        after_delete = fault.snapshot()
        audit_cap(after_delete)
        assert after_delete["available_tokens"] == 400
        print(f"Deleted accepting worker {pod}; 400 of 1,000 tokens still available", flush=True)

        expired = wait_until(fault.snapshot, lambda state: state["conservative_tokens"] == 600, timeout=70)
        audit_cap(expired)
        assert expired["available_tokens"] == 400 and expired["reserved_tokens"] == 0
        recovery_after = wait_until(lambda: metric(prom, "thinkscale_recovery_delay_seconds_count"),
                                    lambda value: value is not None and value >= recovery_before + 1)
        assert wait_until(lambda: metric(prom, "thinkscale_outstanding_reserved_tokens"), lambda value: value == 0) == 0
        request(f"{fixture}/release", {})
        receipt = wait_until(lambda: request(f"{fixture}/status"), lambda status: status["receipt"] is not None)["receipt"]
        assert receipt["dispatch_lease"] == accepted
        with grpc.insecure_channel(grpc_address) as channel:
            api = rpc.WorkerProtocolStub(channel)
            lease = pb.Lease(**receipt["dispatch_lease"])
            for _ in range(2):
                api.ReportUsage(pb.UsageReceipt(dispatch_lease=lease, input_tokens=receipt["input_tokens"],
                                                generated_tokens=receipt["generated_tokens"]), timeout=5)
            try:
                api.CompleteWork(pb.Completion(lease=lease, candidate=receipt["candidate"]), timeout=5)
            except grpc.RpcError as error:
                if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                    raise
            else:
                raise RuntimeError("The expired worker was allowed to publish a result")
        final = fault.snapshot()
        audit_cap(final)
        assert final["available_tokens"] == 750 and final["confirmed_tokens"] == 250
        assert sum(event["kind"] == "attempt_confirmed" for event in final["events"]) == 1
        spans = wait_until(lambda: trace_spans(jaeger, final["trace_id"]),
                           lambda spans: correlated_fault(spans, final["attempts"][0]["id"], pod))
        write(output / "fault-trace.json", {"trace_id": final["trace_id"], "spans": spans})
        write(output / "fault-ledger.json", {"before": before, "after_delete": after_delete, "expired": expired, "final": final})

        replacement = fixture_batch("replacement").wait(timeout=35)
        audit_cap(replacement)
        assert replacement["tasks"][0]["state"] == "verified"
        replacement_spans = wait_until(lambda: trace_spans(jaeger, replacement["trace_id"]), lambda spans:
                                       any(s["operationName"] == "inference.dispatch" for s in spans))
        new_pod = next(tags(span["tags"])["thinkscale.worker.id"] for span in replacement_spans
                       if span["operationName"] == "inference.dispatch")
        assert new_pod != pod
        scheduler = wait_until(lambda: metric(prom, "thinkscale_scheduler_duration_seconds_count"),
                              lambda value: value is not None and value > 0)
        delay = metric(prom, "thinkscale_recovery_delay_seconds_sum")
        write(output / "summary.json", {
            "normal_batch": normal["id"], "lost_pod": pod, "replacement_pod": new_pod,
            "available_before_and_after_deletion": 400, "available_after_duplicate_receipt": final["available_tokens"],
            "confirmed_after_duplicate_receipt": final["confirmed_tokens"], "fault_trace_id": final["trace_id"],
            "prometheus": {"queued_jobs_observed": queue_peak, "reserved_after_dispatch": 600, "reserved_after_recovery": 0,
                           "recoveries_observed": recovery_after - recovery_before, "recovery_delay_seconds_sum": delay,
                           "scheduler_evaluations": scheduler},
        })
        print(f"Replacement {new_pod} finished a batch. Late duplicate receipt released 350 tokens once.", flush=True)


def verify_mlx(kube: list[str], output: Path) -> None:
    with port_forward(kube, "coordinator", 8080) as (address,):
        state = Client(f"http://{address}").submit(
            {"product": {"problem": "Compute 7 times 8.", "answer": "56"}}, token_cap=1300, max_attempts=2,
        ).wait(timeout=100)
    audit_cap(state)
    assert state["state"] == "complete" and state["tasks"][0]["state"] == "verified", state["tasks"]
    write(output / "mlx.json", state)
    print(f"Kubernetes worker verified the MLX result using {state['confirmed_tokens']} of 1,300 tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify the local Kubernetes Phase 8 deployment.")
    parser.add_argument("--kubeconfig", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlx", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.mlx)
    kube = ["kubectl", "--kubeconfig", str(args.kubeconfig), "-n", "thinkscale"]
    if args.mlx:
        verify_mlx(kube, args.output)
    else:
        verify_cluster(kube, args.output)


if __name__ == "__main__":
    main()
