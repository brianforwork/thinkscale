"""Measure fixed-768 task throughput and recovery in a local Kubernetes deployment."""

import argparse
import json
import math
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import grpc

from phase8.demo import audit_cap, port_forward, request, wait_until, write
from thinkscale import Client
from thinkscale.rpc import worker_pb2 as pb
from thinkscale.rpc import worker_pb2_grpc as rpc

TASKS = 500
TOKEN_CAP = 132_000
LIMIT = 768
WORKER_COUNTS = (1, 2, 4, 8)
FAULT_WORKERS = 4
MATH = {"problem": "What is 2 + 2?", "answer": "4"}


def kubectl(kube, *args):
    return subprocess.check_output([*kube, *args], text=True, timeout=180)


def pods(kube, app):
    return json.loads(kubectl(kube, "get", "pods", "-l", f"app={app}", "-o", "json"))["items"]


def is_ready(pod):
    return not pod["metadata"].get("deletionTimestamp") and any(
        condition["type"] == "Ready" and condition["status"] == "True" for condition in pod["status"].get("conditions", [])
    )


def ready_workers(kube, count):
    def scaled(current):
        return len(current) == count and all(is_ready(pod) for pod in current)

    current = wait_until(lambda: pods(kube, "worker"), scaled, timeout=90)
    return sorted(pod["metadata"]["name"] for pod in current)


def scale(kube, count):
    kubectl(kube, "scale", "deployment/worker", f"--replicas={count}")
    return ready_workers(kube, count)


def submit(client, label, count=TASKS):
    tasks = {f"task-{index:04}": MATH for index in range(count)}
    return client.submit(tasks, batch_id=f"load-{label}-{uuid4().hex[:10]}", model="thinkscale-fixture",
                         token_cap=TOKEN_CAP, generation_limit=LIMIT, max_attempts=2)


def complete(batch, timeout=200):
    deadline = time.monotonic() + timeout
    while (remaining := deadline - time.monotonic()) > 0:
        state = batch.snapshot(timeout=min(10, remaining))
        if state["state"] in {"complete", "blocked", "canceled"}:
            return state
        time.sleep(min(1, remaining))
    raise TimeoutError(f"Batch {batch.id} did not finish in {timeout:g} seconds")


def one_event(events, kind, attempt_id=None):
    matches = [event for event in events if event["kind"] == kind and event["attempt_id"] == attempt_id]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {kind} event for {attempt_id}, got {len(matches)}")
    return matches[0]


def timestamp(event):
    return datetime.fromisoformat(event["created_at"])


def percentile_95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def measure(state, task_count=TASKS):
    audit_cap(state)
    tasks, events = state["tasks"], state["events"]
    verified = sum(task["state"] == "verified" for task in tasks)
    if state["state"] != "complete" or len(tasks) != task_count or verified != task_count:
        raise RuntimeError(f"Batch {state['id']} verified {verified}/{task_count} tasks, state {state['state']}")
    if state["token_cap"] != TOKEN_CAP or state["generation_limit"] != LIMIT:
        raise RuntimeError("Batch did not use the fixed limit and shared cap")
    start = timestamp(one_event(events, "batch_created"))
    duration = (timestamp(one_event(events, "batch_completed")) - start).total_seconds()
    reserved = {event["attempt_id"]: timestamp(event) for event in events if event["kind"] == "attempt_reserved"}
    attempts = {attempt["id"]: attempt for attempt in state["attempts"]}
    first_dispatch, reserve_delay = {}, []
    in_use, peak = 0, 0
    for event in events:
        if event["kind"] == "attempt_reserved":
            in_use += event["tokens"]
        elif event["kind"] in {"attempt_released", "attempt_confirmed"}:
            in_use -= attempts[event["attempt_id"]]["token_bound"]
            if event["kind"] == "attempt_confirmed":
                in_use += event["tokens"]
        peak = max(peak, in_use)
        if event["kind"] == "dispatch_granted":
            attempt = event["attempt_id"]
            dispatched = timestamp(event)
            first_dispatch.setdefault(attempts[attempt]["task_id"], (dispatched - start).total_seconds())
            reserve_delay.append((dispatched - reserved[attempt]).total_seconds())
    if len(first_dispatch) != task_count or duration <= 0 or min(reserve_delay) < 0:
        raise RuntimeError(f"Invalid dispatch timestamps for {state['id']}")
    return {
        "batch_id": state["id"], "verified_tasks": verified, "dispatches": len(reserve_delay),
        "duration_seconds": duration, "verified_tasks_per_second": verified / duration,
        "p95_enqueue_to_dispatch_seconds": percentile_95(first_dispatch.values()),
        "p95_reservation_to_dispatch_seconds": percentile_95(reserve_delay),
        "peak_exposure_tokens": peak, "confirmed_tokens": state["confirmed_tokens"],
        "conservative_tokens": state["conservative_tokens"], "available_tokens": state["available_tokens"],
    }


def sweep(kube, output, repetitions):
    metrics = {}
    with port_forward(kube, "coordinator", 8080) as (address,):
        client = Client(f"http://{address}")
        for count in WORKER_COUNTS:
            workers = scale(kube, count)
            measure(complete(submit(client, f"warm-{count}", 12)), 12)
            samples = []
            for rep in range(1, repetitions + 1):
                name = f"steady-{count}-{rep}"
                state = complete(submit(client, name))
                sample = measure(state)
                if sample["dispatches"] != TASKS or sample["conservative_tokens"] or ready_workers(kube, count) != workers:
                    raise RuntimeError(f"An unexpected worker change or lost dispatch affected {name}")
                write(output / f"{name}.json", state)
                samples.append(sample)
                print(f"{count} workers run {rep}: {sample['verified_tasks_per_second']:.2f} verified/s, "
                      f"p95 enqueue-to-dispatch {sample['p95_enqueue_to_dispatch_seconds']:.3f}s", flush=True)
            metrics[count] = {"ready_worker_pods": workers, "runs": samples, "medians": {
                key: statistics.median(sample[key] for sample in samples) for key in (
                    "verified_tasks_per_second", "p95_enqueue_to_dispatch_seconds", "p95_reservation_to_dispatch_seconds",
                )}}
    write(output / "summary.json", {"tasks_per_batch": TASKS, "token_cap": TOKEN_CAP, "generation_limit": LIMIT,
                                     "workers": metrics})


def held_attempt(client, fixture, label):
    request(f"{fixture}/arm", {})
    batch = submit(client, label)
    accepted = wait_until(lambda: request(f"{fixture}/status"), lambda status: status["accepted"] is not None)["accepted"]
    state = batch.snapshot()
    audit_cap(state)
    job = next(job for job in state["jobs"] if job["id"] == accepted["job_id"])
    if job["lease_generation"] != accepted["generation"] or not any(task["state"] == "ready" for task in state["tasks"]):
        raise RuntimeError("Fault injection requires a live grant and an unfinished queue")
    one_event(state["events"], "dispatch_granted", job["attempt_id"])
    return batch, accepted, job, state


def terminal_receipt(fixture):
    request(f"{fixture}/release", {})
    return wait_until(lambda: request(f"{fixture}/status"), lambda status: status["receipt"] is not None)["receipt"]


def worker_crash(kube, fixture, output):
    workers = scale(kube, FAULT_WORKERS)
    with port_forward(kube, "coordinator", 8080, 50051) as (http, grpc_address):
        batch, lease, job, before = held_attempt(Client(f"http://{http}"), fixture, "worker-crash")
        write(output / "worker-before.json", before)
        original = lease["worker_id"]
        if original not in workers:
            raise RuntimeError(f"Accepted worker {original} is not in the benchmark deployment")
        started = time.monotonic()
        kubectl(kube, "delete", "pod", original, "--force", "--grace-period=0", "--wait=true")
        replacement = set(ready_workers(kube, FAULT_WORKERS)) - set(workers)
        replacement_ready = time.monotonic() - started
        if len(replacement) != 1:
            raise RuntimeError(f"Expected one replacement worker, found {replacement}")
        print(f"Killed {original} after the fixture accepted a dispatch; replacement ready in {replacement_ready:.2f}s", flush=True)
        expired = wait_until(batch.snapshot, lambda s: any(e["kind"] == "inference_expired" and
                             e["attempt_id"] == job["attempt_id"] for e in s["events"]), timeout=70)
        expiry_observed = time.monotonic() - started
        audit_cap(expired)
        write(output / "worker-expired.json", expired)
        recovered = complete(batch)
        recovered_at = time.monotonic() - started
        measure(recovered)
        if recovered["conservative_tokens"] != 868:
            raise RuntimeError("The lost dispatch did not retain its full 868-token bound")
        receipt = terminal_receipt(fixture)
        if receipt["dispatch_lease"] != lease:
            raise RuntimeError("The late receipt did not retain the expired lease")
        with grpc.insecure_channel(grpc_address) as channel:
            stub = rpc.WorkerProtocolStub(channel)
            old_lease = pb.Lease(**lease)
            for _ in range(2):
                stub.ReportUsage(pb.UsageReceipt(dispatch_lease=old_lease, input_tokens=receipt["input_tokens"],
                                                generated_tokens=receipt["generated_tokens"]), timeout=5)
            try:
                stub.CompleteWork(pb.Completion(lease=old_lease, candidate=receipt["candidate"]), timeout=5)
            except grpc.RpcError as error:
                if error.code() != grpc.StatusCode.FAILED_PRECONDITION:
                    raise
            else:
                raise RuntimeError("The stale worker posted a result")
        final = batch.snapshot()
        result = measure(final)
        one_event(final["events"], "attempt_confirmed", job["attempt_id"])
        released = final["available_tokens"] - recovered["available_tokens"]
        if released != 618 or final["conservative_tokens"] != 0 or result["dispatches"] != TASKS + 1:
            raise RuntimeError("Recovery did not reconcile or retry the original dispatch exactly once")
        write(output / "worker-final.json", final)
    return {**result, "killed_pod": original, "replacement_pod": replacement.pop(), "lost_attempt": job["attempt_id"],
            "replacement_ready_seconds": replacement_ready, "lease_expiry_observed_seconds": expiry_observed,
            "batch_complete_after_fault_seconds": recovered_at, "tokens_released_by_duplicate_receipt": released,
            "stale_result_rejected": True}


def audit_restart_dispatches(state):
    tasks_by_attempt = {attempt["id"]: attempt["task_id"] for attempt in state["attempts"]}
    dispatched, expired = set(), set()
    latest_by_task = {}
    for event in state["events"]:
        attempt = event["attempt_id"]
        if event["kind"] == "inference_expired":
            if attempt not in dispatched or attempt in expired:
                raise RuntimeError(f"Unexpected inference expiry for {attempt}")
            expired.add(attempt)
        elif event["kind"] == "dispatch_granted":
            task = tasks_by_attempt[attempt]
            previous = latest_by_task.get(task)
            if attempt in dispatched or (previous is not None and previous not in expired):
                raise RuntimeError(f"Duplicate or unfenced grant for {task}")
            dispatched.add(attempt)
            latest_by_task[task] = attempt
    if len(dispatched) != len(state["tasks"]) + len(expired) or len(latest_by_task) != len(state["tasks"]):
        raise RuntimeError("An expired or completed task did not have its expected dispatches")
    conservative = {attempt["id"] for attempt in state["attempts"] if attempt["accounting_state"] == "conservative"}
    if not conservative <= expired:
        raise RuntimeError("A conservative charge is missing its expired grant")
    return expired


def coordinator_restart(kube, fixture, output):
    scale(kube, FAULT_WORKERS)
    [prior] = [pod["metadata"]["name"] for pod in pods(kube, "coordinator") if is_ready(pod)]
    with port_forward(kube, "coordinator", 8080) as (address,):
        batch, _, job, before = held_attempt(Client(f"http://{address}"), fixture, "coordinator-restart")
        write(output / "coordinator-before.json", before)
        started = time.monotonic()
        kubectl(kube, "delete", "pod", prior, "--force", "--grace-period=0", "--wait=true")

    def replacement():
        return next((pod["metadata"]["name"] for pod in pods(kube, "coordinator")
                     if pod["metadata"]["name"] != prior and is_ready(pod)), None)

    new = wait_until(replacement, bool, timeout=90)
    ready_at = time.monotonic() - started
    with port_forward(kube, "coordinator", 8080) as (address,):
        batch.client = Client(f"http://{address}")
        persisted = batch.snapshot()
        audit_cap(persisted)
        attempt = job["attempt_id"]
        same_grant = one_event(before["events"], "dispatch_granted", attempt) == one_event(persisted["events"], "dispatch_granted", attempt)
        accounting = next(item["accounting_state"] for item in persisted["attempts"] if item["id"] == attempt)
        if not same_grant or accounting != "reserved":
            raise RuntimeError("The active grant or reservation did not survive restart")
        write(output / "coordinator-restarted.json", persisted)
        terminal_receipt(fixture)
        restored = wait_until(batch.snapshot, lambda s: any(e["attempt_id"] == attempt and
                              e["kind"] in {"attempt_verified", "inference_expired"} for e in s["events"]), timeout=70)
        resumed_at = time.monotonic() - started
        final = restored if restored["state"] == "complete" else complete(batch)
        completed_at = time.monotonic() - started
        write(output / "coordinator-final.json", final)
        result = measure(final)
        expired = audit_restart_dispatches(final)
        if attempt not in expired:
            one_event(final["events"], "attempt_confirmed", attempt)
            one_event(final["events"], "attempt_verified", attempt)
    return {**result, "old_pod": prior, "new_pod": new, "persisted_attempt": attempt,
            "replacement_ready_seconds": ready_at, "persisted_attempt_resolved_seconds": resumed_at,
            "persisted_attempt_outcome": "expired_and_retried" if attempt in expired else "verified_on_original_grant",
            "expired_dispatches_retried": len(expired),
            "batch_complete_after_fault_seconds": completed_at}


def faults(kube, output):
    with port_forward(kube, "fixture", 8091) as (address,):
        url = f"http://{address}"
        killed = worker_crash(kube, url, output)
        write(output / "worker-crash.json", killed)
        print(f"Worker recovery completed in {killed['batch_complete_after_fault_seconds']:.2f}s", flush=True)
        restarted = coordinator_restart(kube, url, output)
    write(output / "summary.json", {"workers": FAULT_WORKERS, "worker_crash": killed, "coordinator_restart": restarted})
    print(f"Coordinator Ready in {restarted['replacement_ready_seconds']:.2f}s after restart", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sweep", "faults"))
    parser.add_argument("--kubeconfig", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    kube = ["kubectl", "--kubeconfig", str(args.kubeconfig), "-n", "thinkscale"]
    if args.mode == "sweep":
        sweep(kube, args.output, args.repetitions)
    else:
        faults(kube, args.output)


if __name__ == "__main__":
    main()
