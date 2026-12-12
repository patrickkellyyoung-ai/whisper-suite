"""Thread-safe request queue & scheduler (ATLAS-157).

Requests are queued with a timestamp, a priority (higher runs first, FIFO among
equals) and an optional timeout, then executed by at most ``max_concurrency``
worker threads.  Every request owns its own :class:`RequestHandle` (result slot
and :class:`CancellationToken`), and a request function only ever sees its own
token, so concurrent requests cannot observe or mix each other's state.
"""
from __future__ import annotations

import heapq
import itertools
import threading
import time
from enum import Enum
from typing import Any, Callable

from atlas.cancellation import CancelledError, CancellationToken
from atlas.errors import AtlasError


class RequestStatus(str, Enum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


_TERMINAL = {RequestStatus.DONE, RequestStatus.FAILED, RequestStatus.CANCELLED}


class QueueFullError(AtlasError):
    def __init__(self, limit: int):
        super().__init__(code="QUEUE_FULL", subsystem="SCHEDULER", message=f"request queue is full ({limit})")


class SchedulerClosedError(AtlasError):
    def __init__(self):
        super().__init__(code="SCHEDULER_CLOSED", subsystem="SCHEDULER", message="scheduler is shut down")


class RequestHandle:
    """Caller-side view of one request."""

    def __init__(self, request_id: int, priority: int, submitted_at: float, token: CancellationToken, label: str | None):
        self.request_id = request_id
        self.priority = priority
        self.submitted_at = submitted_at
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.label = label
        self.token = token
        self._status = RequestStatus.QUEUED
        self._result: Any = None
        self._error: BaseException | None = None
        self._cond = threading.Condition()

    @property
    def status(self) -> RequestStatus:
        with self._cond:
            return self._status

    @property
    def session_id(self) -> str:
        return self.token.session_id

    def cancel(self, reason: str = "cancelled") -> bool:
        """Cancel (cooperatively if already running). True if this call cancelled it."""
        return self.token.cancel(reason)

    def done(self) -> bool:
        return self.status in _TERMINAL

    def wait(self, timeout: float | None = None) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._status in _TERMINAL, timeout)

    def result(self, timeout: float | None = None) -> Any:
        """Return the request's result, or raise its error / CancelledError / TimeoutError."""
        if not self.wait(timeout):
            raise TimeoutError(f"request {self.request_id} not finished after {timeout}s")
        with self._cond:
            if self._status is RequestStatus.CANCELLED:
                raise CancelledError(self.session_id, self.token.reason or "cancelled")
            if self._error is not None:
                raise self._error
            return self._result

    def _finish(self, status: RequestStatus, result: Any = None, error: BaseException | None = None, now: float = 0.0) -> None:
        with self._cond:
            if self._status in _TERMINAL:
                return
            self._status, self._result, self._error, self.finished_at = status, result, error, now
            self._cond.notify_all()

    def _start(self, now: float) -> bool:
        with self._cond:
            if self._status is not RequestStatus.QUEUED:
                return False
            self._status, self.started_at = RequestStatus.RUNNING, now
            return True


class RequestScheduler:
    def __init__(self, max_concurrency: int = 1, max_queue: int | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError("max_concurrency must be an int >= 1")
        if max_queue is not None and max_queue < 1:
            raise ValueError("max_queue must be >= 1 or None")
        self.max_concurrency = max_concurrency
        self.max_queue = max_queue
        self._clock = clock
        self._cond = threading.Condition()
        self._heap: list[tuple[int, int, RequestHandle, Callable[[CancellationToken], Any]]] = []
        self._seq = itertools.count(1)
        self._running = 0
        self._peak_running = 0
        self._closed = False
        self._counts = {s: 0 for s in _TERMINAL}
        self._workers = [threading.Thread(target=self._worker, name=f"atlas-sched-{i}", daemon=True)
                         for i in range(max_concurrency)]
        for w in self._workers:
            w.start()

    # -- submission ------------------------------------------------------
    def submit(self, fn: Callable[[CancellationToken], Any], *, priority: int = 0,
               timeout: float | None = None, label: str | None = None) -> RequestHandle:
        """Queue ``fn(token)``. ``timeout`` (seconds, from submission) cancels it with reason 'timeout'."""
        if not callable(fn):
            raise TypeError("fn must be callable")
        with self._cond:
            if self._closed:
                raise SchedulerClosedError()
            if self.max_queue is not None and len(self._heap) >= self.max_queue:
                raise QueueFullError(self.max_queue)
            seq = next(self._seq)
            handle = RequestHandle(seq, priority, self._clock(), CancellationToken(timeout=timeout), label)
            heapq.heappush(self._heap, (-priority, seq, handle, fn))
            self._cond.notify()
        return handle

    # -- worker ----------------------------------------------------------
    def _worker(self) -> None:
        while True:
            with self._cond:
                while not self._heap and not self._closed:
                    self._cond.wait()
                if not self._heap:
                    return  # closed and drained
                _, _, handle, fn = heapq.heappop(self._heap)
                if handle.token.is_cancelled:  # cancelled (or timed out) while queued: never run it
                    handle._finish(RequestStatus.CANCELLED, now=self._clock())
                    self._counts[RequestStatus.CANCELLED] += 1
                    continue
                self._running += 1
                self._peak_running = max(self._peak_running, self._running)
                handle._start(self._clock())
            try:
                result = fn(handle.token)
                final, res, err = RequestStatus.DONE, result, None
            except CancelledError:
                final, res, err = RequestStatus.CANCELLED, None, None
            except BaseException as exc:  # noqa: BLE001 - delivered to the caller via result()
                final, res, err = RequestStatus.FAILED, None, exc
            with self._cond:
                self._running -= 1
                self._counts[final] += 1
                handle._finish(final, res, err, self._clock())
                self._cond.notify_all()

    # -- introspection / lifecycle --------------------------------------
    def stats(self) -> dict[str, int]:
        with self._cond:
            return {"queued": len(self._heap), "running": self._running, "peak_running": self._peak_running,
                    "done": self._counts[RequestStatus.DONE], "failed": self._counts[RequestStatus.FAILED],
                    "cancelled": self._counts[RequestStatus.CANCELLED]}

    def shutdown(self, wait: bool = True, cancel_pending: bool = False) -> None:
        with self._cond:
            self._closed = True
            if cancel_pending:
                for _, _, h, _ in self._heap:
                    h.cancel("scheduler shutdown")
            self._cond.notify_all()
        if wait:
            for w in self._workers:
                w.join()

    def __enter__(self) -> "RequestScheduler":
        return self

    def __exit__(self, *exc: object) -> None:
        self.shutdown(wait=True)
