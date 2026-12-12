"""ATLAS-165: local HTTP server with health, readiness, and metrics.

Stdlib-only (`http.server.ThreadingHTTPServer`), bound to 127.0.0.1 by
default with a configurable port, and enforcing a request body size cap
(over-cap requests get 413 before routing).

Endpoints
---------
* ``GET /health`` - liveness: always 200 with the live runtime state
  (``FAILED``/``STOPPED`` report ``status: "degraded"``).
* ``GET /ready`` - readiness: 200 only when the runtime state is
  ``READY``; otherwise 503 with the current state.
* ``GET /metrics`` - Prometheus text exposition: up/ready gauges,
  uptime, and per-route/status request counters, plus any numeric
  gauges supplied by an optional metrics provider.

The runtime state is read through a provider on EVERY request, so the
endpoints reflect the real `atlas.interfaces.RuntimeState` (or the
`atlas.lifecycle.RuntimeState` object's `.state`, a plain string, or a
zero-arg callable returning any of those) as it transitions.
"""
from __future__ import annotations

import argparse
import json
import re
import signal
import threading
import time
from pathlib import Path
from urllib.parse import parse_qs
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_MAX_BODY_BYTES = 1024 * 1024

MetricProvider = Callable[[], dict[str, float]]


def _state_str(value: Any) -> str:
    """Normalize enum / lifecycle-object / str / callable state to a name."""
    if callable(value):
        value = value()
    # atlas.lifecycle.RuntimeState carries its state in `.state`.
    inner = getattr(value, "state", None)
    if isinstance(inner, str):
        return inner
    if inner is not None and not isinstance(value, str):
        return _state_str(inner)
    name = getattr(value, "name", None)  # Enum member (interfaces.RuntimeState)
    if isinstance(name, str):
        return name
    text = str(value).strip()
    return text.split(".")[-1].upper() or "UNKNOWN"


class AtlasHTTPServer(ThreadingHTTPServer):
    # Request workers are explicitly tracked and drained before close. Keeping
    # them non-daemon also prevents interpreter exit from abandoning work if a
    # caller chooses a finite shutdown timeout.
    daemon_threads = False
    block_on_close = False
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, *,
                 state_provider: Any = None,
                 max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
                 metrics_provider: MetricProvider | None = None,
                 shutdown_hook: Callable[[], Any] | None = None,
                 log_path: str | Path | None = None):
        self.state_provider = state_provider
        self.max_body_bytes = int(max_body_bytes)
        self.metrics_provider = metrics_provider
        self.log_path = Path(log_path) if log_path is not None else None
        self.started_at = time.monotonic()
        self._counter_lock = threading.Lock()
        self.request_counts: Counter = Counter()
        self._active_lock = threading.Condition()
        self._active_requests = 0
        self._accepting_requests = True
        self._closing = False
        self._serving = False
        self._serve_thread_id: int | None = None
        self._listener_closed = False
        self._close_lock = threading.Lock()
        self._finalize_lock = threading.Lock()
        self._shutdown_finalized = False
        self._shutdown_finalized_event = threading.Event()
        self.shutdown_hook = shutdown_hook
        self.shutdown_error: str | None = None
        super().__init__(server_address, handler_class)

    @property
    def active_requests(self) -> int:
        """Requests currently in flight (ATLAS-172 CLI status gauge)."""
        with self._active_lock:
            return self._active_requests

    def serve_forever(self, poll_interval: float = 0.5) -> None:
        """Serve requests and convert SIGTERM into an orderly stop request."""
        main_thread = threading.current_thread() is threading.main_thread()
        previous_sigterm = None
        handler = None
        if main_thread:
            previous_sigterm = signal.getsignal(signal.SIGTERM)

            def handle_sigterm(signum, _frame):
                self._begin_shutdown()
                raise KeyboardInterrupt(f"received signal {signum}")

            handler = handle_sigterm
            signal.signal(signal.SIGTERM, handler)
        with self._active_lock:
            self._serving = True
            self._serve_thread_id = threading.get_ident()
        try:
            super().serve_forever(poll_interval=poll_interval)
        finally:
            with self._active_lock:
                self._serving = False
                self._serve_thread_id = None
                self._active_lock.notify_all()
            if main_thread and signal.getsignal(signal.SIGTERM) is handler:
                signal.signal(signal.SIGTERM, previous_sigterm)

    def process_request(self, request, client_address) -> None:
        with self._active_lock:
            if not self._accepting_requests:
                self.shutdown_request(request)
                return
            self._active_requests += 1
        try:
            super().process_request(request, client_address)
        except Exception:
            with self._active_lock:
                self._active_requests -= 1
                self._active_lock.notify_all()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._active_lock:
                self._active_requests -= 1
                self._active_lock.notify_all()
                should_finalize = self._closing and self._active_requests == 0
            if should_finalize:
                self._finalize_shutdown()

    def _begin_shutdown(self) -> None:
        with self._active_lock:
            self._accepting_requests = False
            self._closing = True
        lifecycle = self.state_provider
        stopping = getattr(lifecycle, "stopping", None)
        if callable(stopping) and self.runtime_state() == "READY":
            try:
                stopping()
            except Exception as exc:  # keep shutdown progressing if a hook rejects a transition
                self.shutdown_error = f"lifecycle stopping failed: {type(exc).__name__}: {exc}"

    def _close_listener(self) -> None:
        with self._close_lock:
            if self._listener_closed:
                return
            self._listener_closed = True
            super().server_close()

    def _wait_for_active_requests(self, timeout: float | None) -> bool:
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self._active_lock:
            while self._active_requests:
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._active_lock.wait(remaining)
        return True

    def _finalize_shutdown(self) -> bool:
        with self._finalize_lock:
            if self._shutdown_finalized:
                owner = False
            else:
                self._shutdown_finalized = True
                owner = True
        if not owner:
            self._shutdown_finalized_event.wait()
            return self.shutdown_error is None
        try:
            try:
                if self.shutdown_hook is not None:
                    self.shutdown_hook()
            except Exception as exc:  # report cleanup errors instead of hiding them
                self.shutdown_error = f"shutdown hook failed: {type(exc).__name__}: {exc}"
            lifecycle = self.state_provider
            transition = getattr(lifecycle, "stopped", None)
            if callable(transition) and self.runtime_state() == "STOPPING":
                try:
                    if self.shutdown_error is None:
                        transition()
                    else:
                        failed = getattr(lifecycle, "failed", None)
                        if callable(failed):
                            failed()
                except Exception as exc:
                    self.shutdown_error = f"lifecycle finalization failed: {type(exc).__name__}: {exc}"
        finally:
            self._shutdown_finalized_event.set()
        return self.shutdown_error is None

    def shutdown_gracefully(self, timeout: float | None = None) -> bool:
        """Stop accepting work, stop the serve loop, then drain handlers.

        With no timeout this returns only after every request worker and the
        optional model/resource shutdown hook have completed. A finite timeout
        returns ``False`` while workers continue running; non-daemon workers
        keep the process alive, and the last worker performs deferred cleanup.
        """
        self._begin_shutdown()
        with self._active_lock:
            serving = self._serving
            serve_thread_id = self._serve_thread_id
        if serving:
            if serve_thread_id == threading.get_ident():
                raise RuntimeError("shutdown_gracefully must be called outside serve_forever's thread")
            self.shutdown()
        self._close_listener()
        if not self._wait_for_active_requests(timeout):
            return False
        return self._finalize_shutdown()

    def server_close(self) -> None:
        """Close the listening socket and wait until all accepted work drains."""
        self.shutdown_gracefully(timeout=None)

    # -- state / metrics ---------------------------------------------------
    def runtime_state(self) -> str:
        return _state_str(self.state_provider) if self.state_provider is not None else "CREATED"

    def is_ready(self) -> bool:
        return self.runtime_state() == "READY"

    def record_request(self, route: str, status: int) -> None:
        with self._counter_lock:
            self.request_counts[f'{route}|{status}'] += 1

    def uptime_seconds(self) -> float:
        return time.monotonic() - self.started_at

    def render_metrics(self) -> str:
        state = self.runtime_state()
        lines = [
            "# HELP atlas_up Whether the HTTP server process is up.",
            "# TYPE atlas_up gauge",
            "atlas_up 1",
            "# HELP atlas_ready 1 when runtime state is READY, else 0.",
            "# TYPE atlas_ready gauge",
            f"atlas_ready {1 if state == 'READY' else 0}",
            "# HELP atlas_uptime_seconds Seconds since the server started.",
            "# TYPE atlas_uptime_seconds gauge",
            f"atlas_uptime_seconds {self.uptime_seconds():.3f}",
            "# HELP atlas_requests_total Requests by route and status.",
            "# TYPE atlas_requests_total counter",
        ]
        with self._counter_lock:
            snapshot = dict(self.request_counts)
        for key in sorted(snapshot):
            route, status = key.split("|")
            lines.append(f'atlas_requests_total{{route="{route}",status="{status}"}} {snapshot[key]}')
        if self.metrics_provider is not None:
            try:
                extra = self.metrics_provider() or {}
            except Exception as exc:  # a broken provider must not kill /metrics
                lines.append(f"# metrics provider error: {exc}")
                extra = {}
            for name in sorted(extra):
                if re.fullmatch(r"[a-zA-Z_:][a-zA-Z0-9_:]*", str(name)):
                    try:
                        lines.append(f"{name} {float(extra[name])}")
                    except (TypeError, ValueError):
                        continue
        return "\n".join(lines) + "\n"


class _Handler(BaseHTTPRequestHandler):
    server: AtlasHTTPServer
    protocol_version = "HTTP/1.1"

    # -- helpers -------------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # keep test/server logs clean
        pass

    def _send_json(self, status: int, payload: dict, route: str,
                   extra_headers: dict[str, str] | None = None) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.server.record_request(route, status)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_text(self, status: int, text: str, route: str,
                   content_type: str = "text/plain; version=0.0.4; charset=utf-8") -> None:
        body = text.encode("utf-8")
        self.server.record_request(route, status)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _route_name(self, path: str) -> str:
        return path.split("?", 1)[0] or "/"

    def _body_too_large(self) -> bool:
        raw = self.headers.get("Content-Length")
        if raw is None:
            return False
        try:
            return int(raw) > self.server.max_body_bytes
        except ValueError:
            return False

    # -- routing ---------------------------------------------------------------
    def do_GET(self) -> None:
        path = self._route_name(self.path)
        if path == "/api/logs":
            from atlas.api.logs import recent_logs
            if self.server.log_path is None:
                self._send_json(503, {"error": "runtime log source is not configured"}, path)
                return
            query = parse_qs(self.path.partition("?")[2])
            try:
                limit = int(query.get("limit", ["200"])[0])
                if not 1 <= limit <= 500:
                    raise ValueError("limit must be 1-500")
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)}, path)
                return
            try:
                payload = recent_logs(
                    self.server.log_path, subsystem=query.get("subsystem", [""])[0],
                    limit=limit)
            except FileNotFoundError:
                self._send_json(503, {"error": "runtime log file does not exist"}, path)
                return
            except (ValueError, UnicodeDecodeError) as exc:
                self._send_json(500, {"error": str(exc)}, path)
                return
            except OSError as exc:
                self._send_json(500, {"error": f"runtime log read failed: {exc}"}, path)
                return
            self._send_json(200, payload, path, extra_headers={"Cache-Control": "no-store"})
        elif path == "/health":
            state = self.server.runtime_state()
            degraded = state in ("FAILED", "STOPPED")
            self._send_json(200, {
                "status": "degraded" if degraded else "ok",
                "state": state,
                "ready": state == "READY",
                "uptime_s": round(self.server.uptime_seconds(), 3),
            }, path)
        elif path == "/ready":
            state = self.server.runtime_state()
            ready = state == "READY"
            self._send_json(200 if ready else 503,
                            {"ready": ready, "state": state}, path)
        elif path == "/metrics":
            # Count this scrape too (recorded after render would miss it;
            # render first, then the counter shows on the NEXT scrape -
            # record now so atlas_requests_total includes /metrics itself
            # on subsequent scrapes).
            self._send_text(200, self.server.render_metrics(), path)
        else:
            self._send_json(404, {"error": "not_found", "path": path}, path)

    def do_HEAD(self) -> None:
        self.do_GET()

    def _reject_method(self) -> None:
        path = self._route_name(self.path)
        if self._body_too_large():
            self._send_json(413, {"error": "payload_too_large",
                                  "limit_bytes": self.server.max_body_bytes}, path)
            return
        self._send_json(405, {"error": "method_not_allowed", "path": path}, path,
                        extra_headers={"Allow": "GET, HEAD"})

    do_POST = _reject_method
    do_PUT = _reject_method
    do_PATCH = _reject_method
    do_DELETE = _reject_method


def create_server(
    host: str = DEFAULT_HOST,
    port: int = 0,
    *,
    runtime_state: Any = None,
    state_provider: Any = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    metrics_provider: MetricProvider | None = None,
    shutdown_hook: Callable[[], Any] | None = None,
    log_path: str | Path | None = None,
) -> AtlasHTTPServer:
    """Create (but do not start) the ATLAS HTTP server.

    ``runtime_state`` accepts an ``atlas.interfaces.RuntimeState`` member,
    an ``atlas.lifecycle.RuntimeState`` instance, a plain string, or a
    zero-argument callable returning any of those. ``state_provider`` is
    an alias for callables. Defaults bind 127.0.0.1 on an ephemeral port
    (pass ``port`` to choose); pass ``port=DEFAULT_PORT`` via `main` for
    the fixed CLI default.
    """
    provider = state_provider if state_provider is not None else runtime_state
    return AtlasHTTPServer(
        (host, port), _Handler,
        state_provider=provider,
        max_body_bytes=max_body_bytes,
        metrics_provider=metrics_provider,
        shutdown_hook=shutdown_hook,
        log_path=log_path,
    )


def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT, **kwargs: Any) -> AtlasHTTPServer:
    """Create and run the server until interrupted (Ctrl+C)."""
    server = create_server(host, port, **kwargs)
    bound_host, bound_port = server.server_address[:2]
    print(f"ATLAS HTTP server listening on http://{bound_host}:{bound_port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown_gracefully()
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ATLAS local HTTP server (--health/--ready/--metrics)")
    ap.add_argument("--host", default=DEFAULT_HOST, help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="bind port")
    ap.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    ap.add_argument("--log-path", type=Path, help="existing runtime JSONL log to expose read-only")
    args = ap.parse_args(argv)
    serve(args.host, args.port, max_body_bytes=args.max_body_bytes, log_path=args.log_path)
    return 0


__all__ = [
    "DEFAULT_HOST",
    "DEFAULT_MAX_BODY_BYTES",
    "DEFAULT_PORT",
    "AtlasHTTPServer",
    "create_server",
    "serve",
    "main",
]
