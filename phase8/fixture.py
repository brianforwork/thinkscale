import argparse
import logging
from http.server import ThreadingHTTPServer
from threading import Event, Lock

from thinkscale.backend_http import BackendHandler


class FixtureBackend:
    def __init__(self):
        self.lock = Lock()
        self.release = Event()
        self.armed = False
        self.accepted = None
        self.receipt = None

    def tokenize(self, messages: list) -> list[int]:
        # The short crash fixture is 100 tokens. A longer prompt also gives
        # the release demo two different prepared costs to rank.
        longest = max((len(message["content"]) for message in messages), default=0)
        return list(range(max(100, longest)))

    def generate(self, request: dict) -> dict:
        lease = request.get("dispatch_lease")
        receipt = {"candidate": r"\boxed{4}", "input_tokens": len(request["tokens"]),
                   "generated_tokens": min(150, request["max_tokens"])}
        with self.lock:
            held = self.armed and self.accepted is None
            if held:
                if not isinstance(lease, dict):
                    raise ValueError("Missing original dispatch identity")
                self.accepted = lease
        if held:
            if not self.release.wait(180):
                raise RuntimeError("The test harness did not release the accepted request")
            with self.lock:
                self.receipt = {"dispatch_lease": lease, **receipt}
        return receipt


class Handler(BackendHandler):
    model = "thinkscale-fixture"
    token = ""
    backend = FixtureBackend()

    def generate(self, request: dict) -> dict:
        return self.backend.generate(request)

    def do_GET(self) -> None:
        if self.path == "/status":
            with self.backend.lock:
                data = {"accepted": self.backend.accepted, "receipt": self.backend.receipt}
            self.reply(data)
        else:
            super().do_GET()

    def do_POST(self) -> None:
        if self.path == "/arm":
            with self.backend.lock:
                if self.backend.armed and self.backend.receipt is None:
                    self.send_error(409, "A fixture call is already armed")
                    return
                self.backend.armed = True
                self.backend.accepted = self.backend.receipt = None
                self.backend.release.clear()
        elif self.path == "/release":
            self.backend.release.set()
        else:
            super().do_POST()
            return
        self.reply({"state": "ok"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the deterministic thinkscale verification backend.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        print(f"backend http://{server.server_address[0]}:{server.server_port}", flush=True)
        server.serve_forever()
