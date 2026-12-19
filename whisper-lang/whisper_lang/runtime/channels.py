"""WHISP-089: Typed bounded Channels & structured TaskGroups with cancellation."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Generic, List, TypeVar

T = TypeVar("T")


class ChannelClosedError(RuntimeError):
    """Raised when sending to or receiving from a closed/empty channel."""


class BoundedChannel(Generic[T]):
    """Thread-safe typed bounded channel."""

    def __init__(self, capacity: int = 16) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._q: queue.Queue[T] = queue.Queue(maxsize=capacity)
        self._closed = False
        self._lock = threading.Lock()

    def send(self, item: T, timeout: float | None = 5.0) -> None:
        with self._lock:
            if self._closed:
                raise ChannelClosedError("Channel is closed")
        self._q.put(item, timeout=timeout)

    def recv(self, timeout: float | None = 5.0) -> T:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty as exc:
            with self._lock:
                if self._closed:
                    raise ChannelClosedError("Channel is closed and empty") from exc
            raise

    def close(self) -> None:
        with self._lock:
            self._closed = True


class TaskGroup:
    """Scoped structured concurrency group with cancellation propagation."""

    def __init__(self, max_workers: int = 4) -> None:
        self.cancel_token = threading.Event()
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._futures: List[Future[object]] = []

    def spawn(self, fn: Callable[[threading.Event], object]) -> Future[object]:
        fut = self._pool.submit(fn, self.cancel_token)
        self._futures.append(fut)
        return fut

    def cancel(self) -> None:
        self.cancel_token.set()

    def __enter__(self) -> TaskGroup:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if exc_type is not None:
            self.cancel()
        try:
            for f in self._futures:
                f.result()
        finally:
            self._pool.shutdown(wait=True)
