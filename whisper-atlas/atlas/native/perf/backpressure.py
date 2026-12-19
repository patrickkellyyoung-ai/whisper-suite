"""Graceful backpressure for the inference server: HTTP 429 with Retry-After under overload.

BackpressureGate admits at most `max_inflight` requests at once and lets at most
`max_queue` more wait. Anything beyond that is refused immediately with HTTP 429. The
Retry-After value is estimated from the backlog: the number of requests ahead of a
new arrival, times the recent average service time, divided by the concurrency. It is
always at least 1 second and at most `max_retry_after`.

`make_server` wraps a gate in a small threaded HTTP server. Each request takes a slot
from the gate, runs a handler, and releases the slot. Refused requests get a 429 with a
Retry-After header and a JSON body.

Deliverable: whisper_atlas/atlas/native/perf/backpressure.py
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

EWMA_ALPHA = 0.2


@dataclass(frozen=True)
class Admission:
    admitted: bool
    retry_after: int = 0  # seconds; meaningful only when admitted is False


class BackpressureGate:
    def __init__(self, max_inflight: int, max_queue: int, *, max_retry_after: int = 60,
                 clock: Callable[[], float] = time.monotonic):
        if max_inflight < 1:
            raise ValueError("max_inflight must be at least 1")
        if max_queue < 0:
            raise ValueError("max_queue must be non-negative")
        if max_retry_after < 1:
            raise ValueError("max_retry_after must be at least 1")
        self.max_inflight = max_inflight
        self.max_queue = max_queue
        self.max_retry_after = max_retry_after
        self._clock = clock
        self._cv = threading.Condition()
        self._inflight = 0
        self._waiting = 0
        self._avg_service = 0.5  # seconds, seeded; updated by completed requests
        self._started: dict[int, float] = {}
        self._next_token = 0
        self.rejected = 0

    @property
    def inflight(self) -> int:
        with self._cv:
            return self._inflight

    @property
    def waiting(self) -> int:
        with self._cv:
            return self._waiting

    def _retry_after_locked(self) -> int:
        backlog = self._inflight + self._waiting + 1
        est = backlog * self._avg_service / self.max_inflight
        return max(1, min(self.max_retry_after, math.ceil(est)))

    def acquire(self, timeout: Optional[float] = None):
        """Return (Admission, token). token is None when refused.

        A request is admitted at once if a slot is free. Otherwise it may wait in the
        queue (up to max_queue waiters). If the queue is full, or the timeout passes
        while waiting, it is refused with a Retry-After estimate.
        """
        with self._cv:
            if self._inflight < self.max_inflight:
                return self._admit_locked()
            if self._waiting >= self.max_queue:
                self.rejected += 1
                return Admission(False, self._retry_after_locked()), None
            self._waiting += 1
            try:
                ok = self._cv.wait_for(lambda: self._inflight < self.max_inflight, timeout=timeout)
            finally:
                self._waiting -= 1
            if not ok:
                self.rejected += 1
                return Admission(False, self._retry_after_locked()), None
            return self._admit_locked()

    def _admit_locked(self):
        self._inflight += 1
        token = self._next_token
        self._next_token += 1
        self._started[token] = self._clock()
        return Admission(True), token

    def release(self, token: int) -> None:
        with self._cv:
            started = self._started.pop(token, None)
            if started is None:
                raise KeyError("unknown or already released token")
            elapsed = max(0.0, self._clock() - started)
            self._avg_service = EWMA_ALPHA * elapsed + (1 - EWMA_ALPHA) * self._avg_service
            self._inflight -= 1
            self._cv.notify()


def make_server(gate: BackpressureGate, handler: Callable[[dict], dict], host: str = "127.0.0.1",
                port: int = 0, queue_timeout: float = 0.0) -> ThreadingHTTPServer:
    """HTTP server: POST JSON bodies through the gate; refused requests get 429 + Retry-After."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # keep tests quiet
            return

        def _send(self, status: int, body: dict, headers: Optional[dict] = None) -> None:
            data = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or 0)
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "invalid JSON"})
                return
            admission, token = gate.acquire(timeout=queue_timeout)
            if not admission.admitted:
                self._send(429, {"error": "server overloaded", "retry_after": admission.retry_after},
                           {"Retry-After": str(admission.retry_after)})
                return
            try:
                result = handler(payload)
                self._send(200, result)
            finally:
                gate.release(token)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    """Self-check: 1 slot, 0 queue; two concurrent requests -> one 200 and one 429."""
    import urllib.error
    import urllib.request

    gate = BackpressureGate(max_inflight=1, max_queue=0)
    started = threading.Event()

    def slow(_payload):
        started.set()
        time.sleep(0.6)
        return {"ok": True}

    server = make_server(gate, slow)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        results = {}

        def call(name):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/", data=b"{}", method="POST")
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    results[name] = r.status
            except urllib.error.HTTPError as e:
                results[name] = (e.code, e.headers.get("Retry-After"))

        t1 = threading.Thread(target=call, args=("first",))
        t1.start()
        started.wait(2)
        call("second")
        t1.join()
        codes = sorted(str(v) for v in results.values())
        assert results["first"] == 200, results
        assert isinstance(results["second"], tuple) and results["second"][0] == 429, results
        assert int(results["second"][1]) >= 1
        print("BACKPRESSURE_SELFTEST: PASS")
        return 0
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    sys.exit(main())
