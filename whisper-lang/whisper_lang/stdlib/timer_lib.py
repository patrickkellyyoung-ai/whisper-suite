"""Monotonic countdowns, trailing-edge debounce and leading-edge throttle."""

from __future__ import annotations

import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import dataclass
import logging
import math
import threading
import time
from typing import Callable

from whisper_lang.stdlib.time_lib import Deadline, Duration, sleep

__all__ = ["Countdown", "Debounced", "Throttled", "ThrottleResult",
           "countdown", "debounce", "throttle"]
_LOG = logging.getLogger(__name__)


def _duration(value: float | Duration) -> Duration:
    if isinstance(value, Duration):
        result = value
    else:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("duration must be numeric seconds or a Duration")
        if value < 0 or value > threading.TIMEOUT_MAX or not math.isfinite(value):
            raise ValueError("duration must be finite, non-negative and within thread timeout limits")
        result = Duration.seconds(value)
    if result.is_negative() or result.total_seconds() > threading.TIMEOUT_MAX:
        raise ValueError("duration must be non-negative and within thread timeout limits")
    return result


class Countdown:
    def __init__(self, seconds: float | Duration):
        self.deadline = Deadline.after(_duration(seconds))

    @property
    def remaining(self) -> Duration:
        return self.deadline.remaining()

    @property
    def expired(self) -> bool:
        return self.deadline.expired()

    def wait(self, cancel: threading.Event | None = None) -> bool:
        return sleep(self.remaining, cancel)


def countdown(seconds: float | Duration, cancel: threading.Event | None = None) -> bool:
    return Countdown(seconds).wait(cancel)


class Debounced:
    """Coalesce calls until quiet; close or use a context manager to join the worker.

    Cancel discards pending calls, never a running callback. Callback failures
    are logged and re-raised by wait, subsequent calls and close.
    """

    def __init__(self, seconds: float | Duration, callback: Callable):
        self.delay = _duration(seconds).total_seconds()
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback
        self._condition = threading.Condition()
        self._pending = None
        self._due = 0.0
        self._running = False
        self._closed = False
        self._error: BaseException | None = None
        self._worker = threading.Thread(target=self._run, name="whisper-debounce", daemon=True)
        self._worker.start()

    def _raise_error(self):
        if self._error is not None:
            raise self._error

    def __call__(self, *args, **kwargs) -> None:
        with self._condition:
            self._raise_error()
            if self._closed:
                raise RuntimeError("debouncer is closed")
            self._pending = (args, dict(kwargs))
            self._due = time.monotonic() + self.delay
            self._condition.notify_all()

    def _run(self):
        while True:
            with self._condition:
                while not self._closed:
                    if self._pending is None:
                        self._condition.wait()
                    else:
                        remaining = self._due - time.monotonic()
                        if remaining <= 0:
                            break
                        self._condition.wait(remaining)
                if self._closed:
                    return
                args, kwargs = self._pending
                self._pending = None
                self._running = True
            try:
                self.callback(*args, **kwargs)
            except BaseException as exc:
                _LOG.exception("Debounced callback failed")
                with self._condition:
                    self._error = exc
                    self._closed = True
                    self._pending = None
            finally:
                with self._condition:
                    self._running = False
                    self._condition.notify_all()

    def wait(self, timeout: float | Duration | None = None) -> bool:
        if threading.current_thread() is self._worker:
            raise RuntimeError("a callback cannot wait for its own debouncer")
        end = None if timeout is None else time.monotonic() + _duration(timeout).total_seconds()
        with self._condition:
            while self._pending is not None or self._running:
                self._raise_error()
                remaining = None if end is None else end - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return False
                self._condition.wait(remaining)
            self._raise_error()
            return True

    def cancel(self) -> bool:
        with self._condition:
            self._raise_error()
            pending = self._pending is not None
            self._pending = None
            self._condition.notify_all()
            return pending

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify_all()
        if threading.current_thread() is not self._worker:
            self._worker.join()
        self._raise_error()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


@dataclass(frozen=True)
class ThrottleResult:
    executed: bool
    value: object = None


class Throttled:
    """Run at most once per interval; suppression is explicit in the result."""

    def __init__(self, seconds: float | Duration, callback: Callable):
        self.interval = _duration(seconds).total_seconds()
        if not callable(callback):
            raise TypeError("callback must be callable")
        self.callback = callback
        self._next = 0.0
        self._lock = threading.Lock()

    def __call__(self, *args, **kwargs) -> ThrottleResult:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                return ThrottleResult(False)
            self._next = now + self.interval
        return ThrottleResult(True, self.callback(*args, **kwargs))


def debounce(seconds: float | Duration, callback: Callable) -> Debounced:
    return Debounced(seconds, callback)


def throttle(seconds: float | Duration, callback: Callable) -> Throttled:
    return Throttled(seconds, callback)


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_576_timer.py"), "-q"])
    if result == 0:
        print("WHISP576_TIMER_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
