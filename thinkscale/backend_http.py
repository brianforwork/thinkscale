import argparse
import hmac
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.error import URLError
from urllib.request import Request, urlopen


class RemoteBackendError(RuntimeError):
    pass


class HTTPBackend:
    def __init__(self, url: str, model: str, token: str = ""):
        self.url = url.rstrip("/")
        self.model = model
        self.token = token

    def _call(self, path: str, **payload) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(self.url + path, json.dumps({"model": self.model, **payload}).encode(), headers=headers)
        try:
            with urlopen(request, timeout=120) as reply:
                payload = json.load(reply)
            if not isinstance(payload, dict):
                raise ValueError("Expected a JSON object")
            return payload
        except (OSError, URLError, ValueError) as error:
            raise RemoteBackendError(f"Backend {path} failed: {error}") from error


class RemoteBackend(HTTPBackend):
    """Send a frozen token sequence to a trusted thinkscale backend once."""

    def tokenize(self, messages: list[dict[str, str]]) -> list[int]:
        return self._call("/tokenize", messages=messages)["tokens"]

    def generate(self, tokens: list[int], max_tokens: int, seed: int, *, dispatch_lease=None) -> dict:
        return self._call("/generate", tokens=tokens, max_tokens=max_tokens, seed=seed, dispatch_lease=dispatch_lease)


class BackendHandler(BaseHTTPRequestHandler):
    model: str
    token: str
    backend: object

    def allowed(self) -> bool:
        if not self.token or hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {self.token}"):
            return True
        self.send_error(401)
        return False

    def body(self) -> dict:
        size = int(self.headers.get("Content-Length", 0))
        if not 0 < size <= 4 << 20:
            raise ValueError("Invalid request size")
        payload = json.loads(self.rfile.read(size))
        if not isinstance(payload, dict):
            raise ValueError("Expected a JSON object")
        return payload

    def reply(self, data: dict) -> None:
        body = json.dumps(data).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            # The caller may die after the backend accepted a dispatch.
            logging.info("Backend caller disconnected")

    def do_GET(self) -> None:
        if self.path == "/readyz":
            self.reply({"state": "ready"})
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if not self.allowed():
            return
        if self.path not in {"/tokenize", "/generate"}:
            self.send_error(404)
            return
        try:
            request = self.body()
            if request.get("model") != self.model:
                raise ValueError("Unexpected model")
            if self.path == "/tokenize":
                result = {"tokens": self.backend.tokenize(request["messages"])}
            else:
                result = self.generate(request)
        except (KeyError, ValueError, TypeError):
            self.send_error(400, "Invalid backend request")
            return
        except Exception:
            logging.exception("Inference backend failed")
            self.send_error(500, "Inference backend failed")
            return
        self.reply(result)

    def generate(self, request: dict) -> dict:
        tokens, limit, seed = request["tokens"], request["max_tokens"], request["seed"]
        if type(limit) is not int or limit < 1 or type(seed) is not int:
            raise ValueError("Expected a positive generation limit and an integer seed")
        return self.backend.generate(tokens, limit, seed)


def main() -> None:
    from calibration.assets import assets
    from calibration.run import MLXBackend
    from thinkscale.client import DEFAULT_MODEL

    parser = argparse.ArgumentParser(description="Serve the native MLX backend to a trusted worker.")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8091)
    args = parser.parse_args()
    token = os.environ.get("THINKSCALE_BACKEND_TOKEN", "")
    if args.bind not in {"127.0.0.1", "localhost"} and not token:
        parser.error("A non-loopback address requires THINKSCALE_BACKEND_TOKEN")

    class Handler(BackendHandler):
        pass

    Handler.token = token
    Handler.model = DEFAULT_MODEL
    model_path, _ = assets()
    Handler.backend = MLXBackend(model_path)
    # Serialize Metal work on the same native thread that initialized MLX.
    with HTTPServer((args.bind, args.port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    main()
