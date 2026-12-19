"""Monotonic token buckets and bounded, explicitly classified retry/backoff helpers."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import math
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

__all__ = ["TokenBucket", "RateError", "RateTimeout", "backoff_delay", "retry"]
T = TypeVar("T")


class RateError(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


class RateTimeout(TimeoutError):
    code = "RATE_TIMEOUT"


def _number(name: str, value: float, *, positive: bool = False) -> None:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0 or (positive and value == 0)):
        raise RateError("INVALID_INPUT", f"{name} must be a finite {'positive' if positive else 'nonnegative'} number")


def _integer(name: str, value: int, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < (1 if positive else 0):
        raise RateError("INVALID_INPUT", f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


class TokenBucket:
    """Thread-safe burst capacity with fractional tokens and no partial reservations.

    Blocking acquisition sleeps outside the lock. Timeout bounds waiting, not
    the initial immediate attempt. No FIFO fairness between competing workers
    is promised; callers must share one bucket for a shared rate limit.
    """

    def __init__(self, rate: float, capacity: float, *,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        _number("rate", rate, positive=True)
        _number("capacity", capacity, positive=True)
        if not callable(clock) or not callable(sleep):
            raise RateError("INVALID_INPUT", "clock and sleep must be callable")
        self.rate, self.capacity = float(rate), float(capacity)
        self._clock, self._sleep = clock, sleep
        self._lock = threading.Lock()
        self._tokens = self.capacity
        self._updated = self._now()

    def _now(self) -> float:
        now = self._clock()
        _number("monotonic clock", now)
        return now

    def _request(self, tokens: float) -> None:
        _number("tokens", tokens, positive=True)
        if tokens > self.capacity:
            raise RateError("REQUEST_TOO_LARGE", "requested tokens exceed bucket capacity")

    def _refill(self, now: float) -> None:
        if now < self._updated:
            raise RateError("CLOCK_ROLLBACK", "monotonic clock moved backwards")
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate)
        self._updated = now

    def try_acquire(self, tokens: float = 1) -> bool:
        self._request(tokens)
        with self._lock:
            self._refill(self._now())
            if self._tokens < tokens:
                return False
            self._tokens -= tokens
            return True

    def retry_after(self, tokens: float = 1) -> float:
        self._request(tokens)
        with self._lock:
            self._refill(self._now())
            return max(0.0, (tokens - self._tokens) / self.rate)

    def acquire(self, tokens: float = 1, *, timeout: float | None = None) -> None:
        self._request(tokens)
        if timeout is not None:
            _number("timeout", timeout)
        started = self._now()
        deadline = None if timeout is None else started + timeout
        if deadline is not None:
            _number("timeout deadline", deadline)
        first = True
        while True:
            with self._lock:
                now = self._now()
                self._refill(now)
                if not first and deadline is not None and now > deadline:
                    raise RateTimeout("token acquisition wait timed out")
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return
                if deadline is not None and now >= deadline:
                    raise RateTimeout("token acquisition wait timed out")
                delay = (tokens - self._tokens) / self.rate
                if deadline is not None:
                    delay = min(delay, deadline - now)
                _number("token wait", delay)
            first = False
            self._sleep(delay)


def backoff_delay(attempt: int, *, base: float = 0.1, cap: float = 30,
                  jitter: bool = True, random_fn: Callable[[], float] = random.random) -> float:
    """Capped exponential delay; full jitter samples [0, delay], never over cap."""
    _integer("attempt", attempt)
    _number("base", base, positive=True)
    _number("cap", cap, positive=True)
    if cap < base:
        raise RateError("INVALID_INPUT", "cap cannot be smaller than base")
    if not isinstance(jitter, bool) or not callable(random_fn):
        raise RateError("INVALID_INPUT", "jitter must be bool and random_fn must be callable")
    threshold = max(0, math.ceil(math.log2(cap) - math.log2(base)))
    delay = cap if attempt >= threshold else min(cap, math.ldexp(base, attempt))
    if jitter:
        fraction = random_fn()
        _number("jitter sample", fraction)
        if fraction > 1:
            raise RateError("INVALID_RANDOM", "jitter sample must be in [0,1]")
        delay *= fraction
    return delay


def retry(function: Callable[[], T], *, attempts: int = 3,
          retry_on: tuple[type[Exception], ...] = (TimeoutError, ConnectionError),
          base: float = 0.1, cap: float = 30, jitter: bool = True,
          random_fn: Callable[[], float] = random.random,
          sleep: Callable[[float], None] = time.sleep) -> T:
    """Call up to attempts times; retry only explicit exception types, never failed values.

    Unlike the VM's fixed-delay decorator, this helper has classified failures,
    capped exponential full jitter and no broad exception catch.
    """
    _integer("attempts", attempts, positive=True)
    if not callable(function) or not callable(sleep):
        raise RateError("INVALID_INPUT", "function and sleep must be callable")
    if (not isinstance(retry_on, tuple) or not retry_on or
            any(not isinstance(kind, type) or not issubclass(kind, Exception) or kind is Exception
                for kind in retry_on)):
        raise RateError("INVALID_INPUT", "retry_on must contain specific Exception subclasses")
    backoff_delay(0, base=base, cap=cap, jitter=False)
    if not isinstance(jitter, bool) or not callable(random_fn):
        raise RateError("INVALID_INPUT", "jitter must be bool and random_fn must be callable")
    for attempt in range(attempts):
        try:
            return function()
        except retry_on:
            if attempt + 1 == attempts:
                raise
            sleep(backoff_delay(attempt, base=base, cap=cap, jitter=jitter, random_fn=random_fn))
    raise AssertionError("validated positive attempt count exhausted without a return or exception")


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_319_rate.py"), "-q"])
    if result == 0:
        print("WHISP_319_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
