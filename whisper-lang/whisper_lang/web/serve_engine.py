"""WHISP-471: Reactive 1-file web app engine (`whisper serve app.wh`)."""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit
from whisper_lang.web.api_routes import APIRouter


@dataclass
class AppRoute:
    method: str
    path: str
    handler: Callable[[dict[str, Any], dict[str, Any]], tuple[int, str, str]]


@dataclass
class WhisperWebApp:
    """Reactive 1-file web app engine."""

    title: str = "Whisper App"
    state: dict[str, Any] = field(default_factory=dict)
    routes: dict[tuple[str, str], AppRoute] = field(default_factory=dict)
    _server: ThreadingHTTPServer | None = field(default=None, init=False, repr=False)
    _thread: threading.Thread | None = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    api_routes: APIRouter = field(default_factory=APIRouter, init=False, repr=False)

    def api(self, path: str, *, methods=("GET",)):
        """Register a JSON route beside this app's HTML page routes."""
        return self.api_routes.api(path, methods=methods)

    def route(self, path: str, method: str = "GET"):
        def decorator(fn: Callable[[dict[str, Any], dict[str, Any]], tuple[int, str, str]]):
            self.routes[(method.upper(), path)] = AppRoute(method=method.upper(), path=path, handler=fn)
            return fn
        return decorator

    @classmethod
    def from_wh_source(cls, source: str, title: str = "Whisper App") -> "WhisperWebApp":
        """Parse a 1-file `.wh` web app with `state k = v` declarations."""
        app = cls(title=title)
        for raw in source.splitlines():
            line = raw.strip()
            if line.startswith("state ") and "=" in line:
                lhs, rhs = line[len("state "):].split("=", 1)
                key = lhs.strip()
                val_str = rhs.strip()
                try:
                    val = json.loads(val_str)
                except ValueError:
                    val = val_str.strip("\"'")
                app.state[key] = val

        @app.route("/", "GET")
        def _index(state: dict[str, Any], _req: dict[str, Any]) -> tuple[int, str, str]:
            items = "".join(f"<li><b>{k}</b>: {v}</li>" for k, v in sorted(state.items()))
            html = f"<!doctype html><html><head><title>{app.title}</title></head><body><h1>{app.title}</h1><ul>{items}</ul></body></html>"
            return 200, "text/html; charset=utf-8", html

        @app.route("/api/state", "GET")
        def _get_state(state: dict[str, Any], _req: dict[str, Any]) -> tuple[int, str, str]:
            return 200, "application/json", json.dumps(state)

        @app.route("/api/state", "POST")
        def _post_state(state: dict[str, Any], req: dict[str, Any]) -> tuple[int, str, str]:
            state.update(req)
            return 200, "application/json", json.dumps(state)

        return app

    def start_background(self, host: str = "127.0.0.1", port: int = 0) -> str:
        app = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body_raw = self.rfile.read(length) if length else b""
                if app.api_routes.has_path(self.path):
                    with app._lock:
                        response = app.api_routes.dispatch(
                            method, self.path, body=body_raw,
                            headers={key: value for key, value in self.headers.items()},
                        )
                    payload = response.body.encode("utf-8")
                    self.send_response(response.status)
                    for key, value in response.headers.items():
                        self.send_header(key, value)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    if method.upper() != "HEAD":
                        self.wfile.write(payload)
                    return
                req_data: dict[str, Any] = {}
                if body_raw:
                    try:
                        req_data = json.loads(body_raw.decode("utf-8"))
                    except ValueError:
                        req_data = {}

                target = urlsplit(self.path)
                if target.query and method == "GET":
                    req_data["query"] = {key: values[0] for key, values in
                                         parse_qs(target.query, keep_blank_values=True).items()}
                route = app.routes.get((method, target.path))
                if route is None:
                    payload = json.dumps({"error": "not found"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                with app._lock:
                    status, ctype, text = route.handler(app.state, req_data)
                payload = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_PATCH(self) -> None:
                self._dispatch("PATCH")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

            def do_HEAD(self) -> None:
                self._dispatch("HEAD")

            def do_OPTIONS(self) -> None:
                self._dispatch("OPTIONS")

        self._server = ThreadingHTTPServer((host, port), Handler)
        actual_port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://{host}:{actual_port}"

    def wait(self) -> None:
        if self._thread is None:
            raise RuntimeError("web app has not been started")
        self._thread.join()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
