"""Synchronous bounded retries and a thread-safe failure circuit breaker."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

from functools import wraps
import inspect
import logging
import math
import threading
import time

LOG = logging.getLogger(__name__)


def _seconds(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _errors(exceptions):
    if (not isinstance(exceptions, tuple) or not exceptions
            or any(not isinstance(e, type) or not issubclass(e, Exception) for e in exceptions)):
        raise ValueError("exceptions must be a nonempty tuple of Exception subclasses")


def _sync(function):
    if (not callable(function) or inspect.iscoroutinefunction(function)
            or inspect.iscoroutinefunction(getattr(function, "__call__", None))):
        raise TypeError("wrapper requires a synchronous callable")


def retry(*, attempts=3, delay=0.1, backoff=2.0, max_delay=10.0,
          exceptions=(OSError, TimeoutError)):
    """Retry only selected exceptions; exhaustion raises the original error."""
    if type(attempts) is not int or not 1 <= attempts <= 10000:
        raise ValueError("attempts must be 1..10000")
    delay, backoff, max_delay = (_seconds(delay, "delay"), _seconds(backoff, "backoff"),
                                 _seconds(max_delay, "max_delay"))
    if backoff < 1:
        raise ValueError("backoff must be at least one")
    _errors(exceptions)
    def decorate(function):
        _sync(function)
        @wraps(function)
        def wrapped(*args, **kwargs):
            wait = min(delay, max_delay)
            for attempt in range(1, attempts + 1):
                try:
                    return function(*args, **kwargs)
                except exceptions:
                    if attempt == attempts:
                        raise
                    LOG.warning("Retrying %s after attempt %d/%d; delay %.3fs",
                                getattr(function, "__name__", type(function).__name__), attempt, attempts, wait)
                    time.sleep(wait)
                    wait = min(max_delay, wait * backoff)
        return wrapped
    return decorate


class CircuitOpen(RuntimeError):
    """A backend call was not attempted because its circuit is open."""


class CircuitBreaker:
    def __init__(self, *, failures=3, reset_after=30.0, exceptions=(OSError, TimeoutError)):
        if type(failures) is not int or failures < 1:
            raise ValueError("failures must be a positive integer")
        self.threshold = failures
        self.reset_after = _seconds(reset_after, "reset_after")
        _errors(exceptions)
        self.exceptions = exceptions
        self._lock = threading.Lock()
        self._state = "closed"
        self._failures = 0
        self._retry_at = 0.0
        self._generation = 0

    @property
    def state(self):
        with self._lock:
            return self._state

    def __call__(self, function):
        _sync(function)
        @wraps(function)
        def wrapped(*args, **kwargs):
            return self.call(function, *args, **kwargs)
        return wrapped

    def call(self, function, *args, **kwargs):
        _sync(function)
        with self._lock:
            if self._state == "half-open":
                raise CircuitOpen("recovery probe is already running")
            if self._state == "open":
                if time.monotonic() < self._retry_at:
                    raise CircuitOpen("circuit is cooling down")
                self._state = "half-open"
                self._generation += 1
            generation = self._generation
            probe = self._state == "half-open"
        outcome = None
        try:
            result = function(*args, **kwargs)
        except self.exceptions:
            outcome = False
            raise
        else:
            outcome = True
            return result
        finally:
            with self._lock:
                # Results from calls started before a trip cannot reset it.
                if generation == self._generation:
                    if probe:
                        if outcome is True:
                            self._state, self._failures = "closed", 0
                        else:
                            self._state = "open"
                            self._retry_at = time.monotonic() + self.reset_after
                        self._generation += 1
                    elif outcome is True:
                        self._failures = 0
                    elif outcome is False:
                        self._failures += 1
                        if self._failures >= self.threshold:
                            self._state = "open"
                            self._retry_at = time.monotonic() + self.reset_after
                            self._generation += 1
                            LOG.warning("Circuit opened after %d failures", self._failures)


EXPORTS = {"retry": retry, "CircuitBreaker": CircuitBreaker, "CircuitOpen": CircuitOpen}


def main():
    calls = []
    @retry(attempts=3, delay=0)
    def recover():
        calls.append(1)
        if len(calls) < 3:
            raise OSError("temporary failure")
        return 42
    assert recover() == 42 and len(calls) == 3
    print("WHISP-577 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
