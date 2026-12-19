"""Loopback-only offline HTTP fixtures with request recording and cleanup."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import json
import re
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable
from urllib.parse import urlsplit


@dataclass(frozen=True)
class RecordedRequest:
    method: str
    target: str
    headers: tuple[tuple[str, str], ...]
    body: bytes


@dataclass(frozen=True)
class Response:
    body: bytes = b""
    status: int = 200
    headers: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        if not isinstance(self.body, bytes):
            raise TypeError("response body must be bytes")
        if type(self.status) is not int or not 200 <= self.status <= 599:
            raise ValueError("response status must be 200..599")
        if self.status in (204, 304) and self.body:
            raise ValueError("204 and 304 responses cannot contain a body")
        for name, value in self.headers:
            if (not re.fullmatch(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+", name)
                    or "\r" in value or "\n" in value):
                raise ValueError("invalid response header")
            if name.lower() in {"content-length", "connection", "transfer-encoding"}:
                raise ValueError("response framing headers are managed by the server")
            value.encode("latin-1")

    @classmethod
    def json(cls, value, status: int = 200) -> Response:
        return cls(json.dumps(value, ensure_ascii=True, allow_nan=False).encode(),
                   status, (("Content-Type", "application/json"),))


class MockHTTP:
    """Exact method/path routes; queries remain visible in recorded requests."""

    def __init__(self, *, max_body: int = 1024 * 1024, max_requests: int = 1000):
        if type(max_body) is not int or max_body < 0:
            raise ValueError("max_body must be a nonnegative integer")
        if type(max_requests) is not int or max_requests < 1:
            raise ValueError("max_requests must be a positive integer")
        self.max_body, self.max_requests = max_body, max_requests
        self._routes: dict[tuple[str, str], Response | Callable[[RecordedRequest], Response]] = {}
        self._requests: list[RecordedRequest] = []
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def route(self, method: str, path: str, response: Response | Callable[[RecordedRequest], Response]):
        method = method.upper()
        if method not in {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}:
            raise ValueError("unsupported HTTP method")
        if not path.startswith("/") or urlsplit(path).path != path:
            raise ValueError("route must be a path without query or fragment")
        if not isinstance(response, Response) and not callable(response):
            raise TypeError("route requires a Response or callback")
        with self._lock:
            key = (method, path)
            if key in self._routes:
                raise ValueError("duplicate route")
            self._routes[key] = response
        return self

    @property
    def requests(self) -> tuple[RecordedRequest, ...]:
        with self._lock:
            return tuple(self._requests)

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("mock server is not running")
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self):
        if self._server is not None:
            raise RuntimeError("mock server is already running")
        owner = self

        class Handler(BaseHTTPRequestHandler):
            timeout = 2

            def handle_route(self):
                if self.headers.get("Transfer-Encoding"):
                    self.send_error(501, "chunked requests are not supported")
                    return
                lengths = self.headers.get_all("Content-Length", [])
                if len(lengths) > 1 or (lengths and not lengths[0].isdigit()):
                    self.send_error(400, "invalid Content-Length")
                    return
                length = int(lengths[0]) if lengths else 0
                if length > owner.max_body:
                    self.send_error(413, "request body exceeds limit")
                    return
                body = self.rfile.read(length)
                if len(body) != length:
                    self.send_error(400, "truncated body")
                    return
                request = RecordedRequest(self.command, self.path, tuple(self.headers.items()), body)
                with owner._lock:
                    full = len(owner._requests) >= owner.max_requests
                    if not full:
                        owner._requests.append(request)
                    route = owner._routes.get((self.command, urlsplit(self.path).path))
                if full:
                    response = Response(b"request recording limit exceeded", 429)
                elif route is None:
                    response = Response(b"unmatched mock route", 404)
                else:
                    response = route(request) if callable(route) else route
                if not isinstance(response, Response):
                    raise TypeError("mock callback must return Response")
                self.send_response(response.status)
                for name, value in response.headers:
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(response.body)))
                self.send_header("Connection", "close")
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(response.body)

            do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = handle_route

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = False
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        self._thread.start()
        return self

    def close(self):
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join()
        self._server = self._thread = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


EXPORTS = {"MockHTTP": MockHTTP, "Response": Response}


def main():
    from urllib.request import urlopen
    with MockHTTP().route("GET", "/ready", Response.json({"ready": True})) as server:
        with urlopen(server.url + "/ready", timeout=2) as response:
            assert json.loads(response.read()) == {"ready": True}
        assert len(server.requests) == 1
    print("WHISP-591 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
