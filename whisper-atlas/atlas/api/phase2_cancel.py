"""Backend-independent Stop/disconnect boundary for K-quant/MoE token streams.

Wrap a generation factory receiving CancellationToken, with a cleanup callback
owning that request's KV pages. Cancellation cannot preempt a running CUDA
kernel: it stops at the next cooperative boundary, emits no further token,
then releases resources. Suspended streams release resources immediately.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Callable, Generic, Iterator, TypeVar

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cancellation import CancellationToken

T = TypeVar("T")


class CancellationStream(Iterator[T], Generic[T]):
    def __init__(
        self, factory: Callable[[CancellationToken], Iterator[T]],
        cleanup: Callable[[], None], *,
        token: CancellationToken | None = None,
        is_disconnected: Callable[[], bool] | None = None,
    ):
        self.token = token if token is not None else CancellationToken()
        self._cleanup = cleanup
        self._is_disconnected = is_disconnected
        self._lock = threading.Lock()
        self._closed = False
        created = False
        try:
            self._source = iter(factory(self.token))
            created = True
        finally:
            if not created:
                cleanup()
        self.token.on_cancel(self._on_cancel)

    @property
    def closed(self) -> bool:
        return self._closed

    def _finish(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            close = getattr(self._source, "close", None)
            if close is not None:
                close()
        finally:
            self._cleanup()

    def _on_cancel(self, _token: CancellationToken) -> None:
        if self._lock.acquire(blocking=False):
            try:
                self._finish()
            finally:
                self._lock.release()

    def _check(self) -> None:
        self.token.check()
        if self._is_disconnected is not None:
            disconnected = self._is_disconnected()
            if not isinstance(disconnected, bool):
                raise TypeError("is_disconnected must return bool")
            if disconnected:
                self.token.cancel("client_disconnected")
            self.token.check()

    def __iter__(self) -> "CancellationStream[T]":
        return self

    def __next__(self) -> T:
        with self._lock:
            if self._closed:
                self.token.check()
                raise StopIteration
            produced = False
            try:
                self._check()
                item = next(self._source)
                self._check()
                produced = True
                return item
            finally:
                if not produced:
                    self._finish()

    def cancel(self, reason: str = "stop_button") -> bool:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("cancellation reason must be a nonempty string")
        changed = self.token.cancel(reason)
        self._on_cancel(self.token)
        return changed

    def close(self) -> None:
        if not self._closed:
            self.cancel("stream_closed")

    def __enter__(self) -> "CancellationStream[T]":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


class Phase2Cancellation:
    """Request registry for a Stop route; source/cleanup errors propagate."""

    def __init__(self):
        self._streams: dict[str, CancellationStream] = {}
        self._lock = threading.RLock()

    @property
    def active_requests(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._streams))

    def start(
        self, request_id: str,
        factory: Callable[[CancellationToken], Iterator[T]],
        cleanup: Callable[[], None], *,
        is_disconnected: Callable[[], bool] | None = None,
    ) -> CancellationStream[T]:
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        with self._lock:
            if request_id in self._streams:
                raise ValueError(f"request already active: {request_id}")

            def finish() -> None:
                try:
                    cleanup()
                finally:
                    with self._lock:
                        if request_id in self._streams:
                            del self._streams[request_id]

            stream = CancellationStream(
                factory, finish, token=CancellationToken(session_id=request_id),
                is_disconnected=is_disconnected,
            )
            self._streams[request_id] = stream
            return stream

    def stop(self, request_id: str, reason: str = "stop_button") -> bool:
        with self._lock:
            if request_id not in self._streams:
                raise KeyError(f"request is not active: {request_id}")
            stream = self._streams[request_id]
        return stream.cancel(reason)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_phase2_cancel.py"), "-q"])
    if result == 0:
        print("ATLAS_429_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
