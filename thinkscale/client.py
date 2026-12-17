import json
import time
from collections.abc import Mapping
from urllib.parse import quote
from urllib.request import Request, urlopen
from uuid import uuid4

from calibration.assets import MODEL, MODEL_REVISION

DEFAULT_MODEL = f"{MODEL}@{MODEL_REVISION}"


class Client:
    def __init__(self, url: str = "http://127.0.0.1:8080"):
        self.url = url.rstrip("/")

    def submit(
        self,
        tasks: Mapping[str, dict],
        *,
        token_cap: int,
        batch_id: str | None = None,
        workload: str = "math",
        model: str = DEFAULT_MODEL,
        backend: str = "mlx",
        generation_limit: int = 768,
        max_attempts: int = 3,
        policy: str = "round_robin",
        inference_slots: int = 0,
    ) -> "Batch":
        request = {
            "id": str(uuid4()) if batch_id is None else batch_id,
            "policy": policy,
            "token_cap": token_cap,
            "workload": workload,
            "model": model,
            "backend": backend,
            "generation_limit": generation_limit,
            "max_attempts": max_attempts,
            "inference_slots": inference_slots,
            "tasks": [{"id": task_id, "input": task} for task_id, task in tasks.items()],
        }
        result = self._request("/batches", request)
        return Batch(self, result["id"])

    def _request(self, path: str, payload: dict | None = None, timeout: float = 10) -> dict:
        data = json.dumps(payload).encode() if payload is not None else None
        request = Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)


class Batch:
    def __init__(self, client: Client, batch_id: str):
        self.client = client
        self.id = batch_id

    def snapshot(self, *, timeout: float = 10) -> dict:
        return self.client._request(f"/batches/{quote(self.id, safe='')}", timeout=timeout)

    def cancel_task(self, task_id: str) -> None:
        batch, task = quote(self.id, safe=""), quote(task_id, safe="")
        self.client._request(f"/batches/{batch}/tasks/{task}/cancel", {})

    def wait(self, *, timeout: float = 120) -> dict:
        deadline = time.monotonic() + timeout
        while (remaining := deadline - time.monotonic()) > 0:
            state = self.snapshot(timeout=min(10, remaining))
            if state["state"] in {"complete", "blocked", "canceled"}:
                return state
            time.sleep(min(0.25, max(0, deadline - time.monotonic())))
        raise TimeoutError(f"Batch {self.id} did not finish in {timeout:g} seconds")
