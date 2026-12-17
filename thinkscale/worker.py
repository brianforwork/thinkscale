import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Event, Thread
from typing import Protocol
from uuid import uuid4

import grpc

from thinkscale.client import DEFAULT_MODEL
from thinkscale.backend_http import RemoteBackend, RemoteBackendError
from thinkscale.backend_vllm import VLLMBackend
from thinkscale.rpc import worker_pb2 as pb
from thinkscale.rpc import worker_pb2_grpc as rpc

RPC_TIMEOUT = 5
TRANSIENT = {grpc.StatusCode.UNAVAILABLE, grpc.StatusCode.DEADLINE_EXCEEDED}


@dataclass(frozen=True)
class Preparation:
    task_id: str
    attempt_number: int
    previous_outcome: str
    feedback: str


class Backend(Protocol):
    def tokenize(self, messages: list[dict[str, str]]) -> list[int]: ...

    def generate(self, tokens: list[int], max_tokens: int, seed: int) -> dict: ...


class Worker:
    def __init__(
        self,
        address: str,
        *,
        worker_id: str,
        workload: str,
        model: str,
        backend: Backend,
        build_request: Callable[[dict, Preparation], tuple[list[dict[str, str]], int]],
        verify: Callable[[dict, str], tuple[str, str]],
        backend_kind: str = "mlx",
    ):
        self.address = address
        self.identity = pb.ClaimRequest(worker_id=worker_id, workload=workload, model=model, backend=backend_kind)
        self.backend = backend
        self.build_request = build_request
        self.verify = verify

    def run(self) -> None:
        with grpc.insecure_channel(self.address, options=[("grpc.enable_retries", 0)]) as channel:
            stub = rpc.WorkerProtocolStub(channel)
            while True:
                try:
                    reply = stub.ClaimWork(self.identity, timeout=RPC_TIMEOUT, wait_for_ready=True)
                    if not reply.HasField("work"):
                        time.sleep(0.25)
                        continue
                    self._execute(stub, reply.work)
                except grpc.RpcError as error:
                    if error.code() in TRANSIENT:
                        logging.warning("Coordinator RPC interrupted: %s", error.details())
                        time.sleep(0.5)
                    elif error.code() == grpc.StatusCode.FAILED_PRECONDITION:
                        logging.warning("Coordinator rejected work: %s", error.details())
                    else:
                        raise
                except RemoteBackendError as error:
                    logging.warning("%s", error)
                    time.sleep(0.5)

    def _execute(self, stub: rpc.WorkerProtocolStub, work: pb.Work) -> None:
        phase = work.WhichOneof("phase")
        logging.info("%s batch=%s task=%s attempt=%s", phase, work.batch_id, work.task_id, work.attempt_number)
        result = pb.Completion(lease=work.lease)
        with heartbeat(stub, work.lease) as lease_lost:
            if phase == "prepare":
                context = Preparation(
                    work.task_id, work.attempt_number, work.prepare.previous_outcome, work.prepare.feedback
                )
                messages, seed = self.build_request(json.loads(work.task_json), context)
                result.prepared.CopyFrom(pb.PreparedRequest(
                    model=self.identity.model,
                    generation_limit=work.generation_limit,
                    token_ids=self.backend.tokenize(messages),
                    seed=seed,
                ))
            elif phase == "inference":
                # A lost response leaves the attempt charged at its bound until it is reconciled.
                if lease_lost.is_set():
                    return
                grant = stub.BeginInference(work.lease, timeout=RPC_TIMEOUT)
                if not grant.granted or lease_lost.is_set():
                    return
                request = grant.request
                if request.model != self.identity.model or request.generation_limit != work.generation_limit:
                    raise RuntimeError("Dispatch grant does not match the worker's model or generation limit")
                arguments = (list(request.token_ids), request.generation_limit, request.seed)
                if isinstance(self.backend, RemoteBackend):
                    receipt = self.backend.generate(*arguments, dispatch_lease={
                        "job_id": work.lease.job_id, "generation": work.lease.generation, "worker_id": work.lease.worker_id,
                    })
                else:
                    receipt = self.backend.generate(*arguments)
                retry_receipt(stub.ReportUsage, pb.UsageReceipt(
                    dispatch_lease=work.lease,
                    input_tokens=receipt["input_tokens"],
                    generated_tokens=receipt["generated_tokens"],
                    backend_contract_violation=receipt.get("backend_contract_violation", False),
                ))
                result.candidate = receipt["candidate"]
            elif phase == "verify":
                task = json.loads(work.task_json)
                for _ in range(3):
                    if lease_lost.is_set():
                        return
                    outcome, feedback = self.verify(task, work.verify.candidate)
                    if outcome != "verifier_error":
                        break
                result.verification.CopyFrom(pb.Verification(outcome=outcome, feedback=feedback))
            else:
                raise RuntimeError(f"Unsupported worker phase {phase!r}")
            if not lease_lost.is_set():
                retry_receipt(stub.CompleteWork, result)


@contextmanager
def heartbeat(stub: rpc.WorkerProtocolStub, lease: pb.Lease) -> Iterator[Event]:
    stop = Event()
    lease_lost = Event()

    def renew() -> None:
        while not stop.wait(10):
            try:
                stub.Heartbeat(lease, timeout=RPC_TIMEOUT)
            except grpc.RpcError as error:
                if error.code() not in TRANSIENT:
                    logging.warning("Lease heartbeat was rejected: %s", error.details())
                    lease_lost.set()
                    return

    thread = Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield lease_lost
    finally:
        stop.set()
        thread.join()


def retry_receipt(method, request) -> None:
    for attempt in range(3):
        try:
            method(request, timeout=RPC_TIMEOUT)
            return
        except grpc.RpcError as error:
            if error.code() not in TRANSIENT or attempt == 2:
                raise
            time.sleep(0.25)


def main() -> None:
    from calibration.workload import attempt_seed, build_messages, grade, parse_expression

    parser = argparse.ArgumentParser(description="Run a thinkscale math worker")
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--worker-id", default=f"mlx-{uuid4()}")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=("mlx", "vllm"), default="mlx")
    parser.add_argument("--backend-url", default=os.environ.get("THINKSCALE_BACKEND_URL"))
    config = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    def prepare(task: dict, context: Preparation) -> tuple[list[dict[str, str]], int]:
        messages = build_messages(task["problem"], context.previous_outcome)
        return messages, attempt_seed(context.task_id, 0, context.attempt_number)

    def verify(task: dict, candidate: str) -> tuple[str, str]:
        outcome, _, error = grade(parse_expression(task["answer"]), candidate)
        return outcome, error or ""

    if config.backend == "vllm":
        if not config.backend_url:
            parser.error("The vLLM worker requires --backend-url or THINKSCALE_BACKEND_URL")
        backend = VLLMBackend(config.backend_url, config.model, os.environ.get("THINKSCALE_BACKEND_TOKEN", ""))
    elif config.backend_url:
        backend = RemoteBackend(config.backend_url, config.model, os.environ.get("THINKSCALE_BACKEND_TOKEN", ""))
    else:
        from calibration.assets import assets
        from calibration.run import MLXBackend

        if config.model != DEFAULT_MODEL:
            parser.error("The native worker uses the pinned MLX model")
        model_path, _ = assets()
        backend = MLXBackend(model_path)
    worker = Worker(config.address, worker_id=config.worker_id, workload="math", model=config.model,
                    backend=backend, build_request=prepare, verify=verify, backend_kind=config.backend)
    worker.run()


if __name__ == "__main__":
    main()
