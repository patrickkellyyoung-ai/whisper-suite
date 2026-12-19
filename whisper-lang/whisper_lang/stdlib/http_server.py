"""Local HTTP routes and a small Result-returning client."""

from __future__ import annotations

import sys

if sys.path and sys.path[0].replace("\\", "/").endswith("stdlib"):
    sys.path.pop(0)

import json
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


@dataclass(frozen=True)
class Ok:
    status: int
    body: bytes
    headers: dict

    def text(self) -> str:
        return self.body.decode("utf-8")


@dataclass(frozen=True)
class Err:
    code: str
    message: str


class App:
    def __init__(self):
        self.routes: dict[tuple[str, str], object] = {}

    def get(self, path: str, handler) -> None:
        self.routes[("GET", path)] = handler

    def post(self, path: str, handler) -> None:
        self.routes[("POST", path)] = handler

    def serve(self, host: str = "127.0.0.1", port: int = 0) -> "Running":
        app = self

        class Handler(BaseHTTPRequestHandler):
            def _go(self):
                length = int(self.headers.get("Content-Length", "0") or 0)
                payload = self.rfile.read(length) if length else b""
                handler = app.routes.get((self.command, self.path))
                if handler is None:
                    body, status = b"not found", 404
                else:
                    result = handler(payload)
                    if isinstance(result, tuple):
                        status, body = result
                    else:
                        status, body = 200, result
                    if isinstance(body, str):
                        body = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._go()

            def do_POST(self):
                self._go()

            def log_message(self, fmt, *args):
                return

        server = ThreadingHTTPServer((host, port), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        bound = server.server_address[1]
        return Running(server, thread, f"http://{host}:{bound}")


class Running:
    def __init__(self, server, thread, base: str):
        self.server = server
        self.thread = thread
        self.base = base

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def request(method: str, url: str, body: bytes = b"", headers: dict | None = None) -> Ok | Err:
    req = Request(url, data=body if method != "GET" else None, method=method, headers=headers or {})
    try:
        with urlopen(req, timeout=3) as response:
            payload = response.read()
            return Ok(response.status, payload, dict(response.headers))
    except HTTPError as exc:
        return Ok(exc.code, exc.read(), dict(exc.headers or {}))
    except URLError as exc:
        return Err("network", str(exc.reason))


def main() -> None:
    app = App()
    app.get("/hello", lambda _body: "hello")
    app.post("/echo", lambda body: (200, body))
    running = app.serve()
    try:
        got = request("GET", running.base + "/hello")
        if not isinstance(got, Ok) or got.text() != "hello" or got.status != 200:
            raise SystemExit(f"get {got}")
        echoed = request("POST", running.base + "/echo", b'{"n":1}')
        if not isinstance(echoed, Ok) or echoed.body != b'{"n":1}':
            raise SystemExit(f"post {echoed}")
        missing = request("GET", running.base + "/missing")
        if not isinstance(missing, Ok) or missing.status != 404:
            raise SystemExit(f"missing {missing}")
        parsed = json.loads(echoed.text())
        if parsed != {"n": 1}:
            raise SystemExit(parsed)
    finally:
        running.close()
    print("get=hello post=echo status404=1")
    print("WHISP-297_OK")
    print("PASS")


if __name__ == "__main__":
    main()
