"""Thread-safe token/cost reservations and cooperative monotonic AI deadlines.

Usage must come from an explicit meter, never a guessed character/token ratio.
run() reserves a caller-supplied upper bound before invoking a provider, settles
actual usage afterward, and withholds over-budget results. Failed/unmetered calls
conservatively consume their reservation. Deadlines cannot interrupt a blocking
provider; callers must also configure that provider's own timeout.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import threading
import time

__all__ = ["Usage", "Budget", "BudgetExceeded", "budget", "current_budget", "record_usage", "budgeted_handler"]


class BudgetExceeded(RuntimeError):
    def __init__(self, dimension, message):
        self.dimension = dimension
        self.code = "AI_BUDGET_EXCEEDED"
        super().__init__(message)


def _tokens(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("tokens must be a nonnegative integer")
    return value


def _cost(value):
    if isinstance(value, bool) or not isinstance(value, (Decimal, str, int, float)):
        raise ValueError("cost must be a finite nonnegative decimal amount")
    try:
        value = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("cost must be a finite nonnegative decimal amount") from exc
    if not value.is_finite() or value < 0:
        raise ValueError("cost must be a finite nonnegative decimal amount")
    return value


@dataclass(frozen=True)
class Usage:
    tokens: int = 0
    cost: Decimal = Decimal(0)

    def __post_init__(self):
        object.__setattr__(self, "tokens", _tokens(self.tokens))
        object.__setattr__(self, "cost", _cost(self.cost))


class Budget:
    def __init__(self, *, max_tokens=None, max_cost=None, timeout=None, clock=time.monotonic):
        if max_tokens is None and max_cost is None and timeout is None:
            raise ValueError("at least one budget limit is required")
        self.max_tokens = None if max_tokens is None else _tokens(max_tokens)
        self.max_cost = None if max_cost is None else _cost(max_cost)
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                                    or not math.isfinite(timeout) or timeout < 0):
            raise ValueError("timeout must be finite and nonnegative")
        if not callable(clock):
            raise ValueError("clock must be callable")
        self.timeout = timeout
        self._clock = clock
        self._lock = threading.Lock()
        self._used = Usage()
        self._reserved = Usage()
        self._started = self._last = self._now()

    def _now(self):
        value = self._clock()
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("monotonic clock must return a finite number")
        return value

    def _check_locked(self, extra=Usage()):
        now = self._now()
        if now < self._last:
            raise ValueError("monotonic clock moved backwards")
        self._last = now
        if self.timeout is not None and now - self._started >= self.timeout:
            raise BudgetExceeded("latency", "AI budget deadline expired")
        tokens = self._used.tokens + self._reserved.tokens + extra.tokens
        cost = self._used.cost + self._reserved.cost + extra.cost
        if self.max_tokens is not None and tokens > self.max_tokens:
            raise BudgetExceeded("tokens", f"AI token budget exceeded: {tokens} > {self.max_tokens}")
        if self.max_cost is not None and cost > self.max_cost:
            raise BudgetExceeded("cost", f"AI cost budget exceeded: {cost} > {self.max_cost}")

    @property
    def usage(self):
        with self._lock:
            return self._used

    @property
    def reserved(self):
        with self._lock:
            return self._reserved

    def check(self):
        with self._lock:
            self._check_locked()

    def charge(self, tokens=0, cost=0):
        """Record known actual usage even if it exceeds a limit; then raise."""
        actual = Usage(tokens, cost)
        with self._lock:
            self._used = Usage(self._used.tokens + actual.tokens, self._used.cost + actual.cost)
            self._check_locked()
        return self.usage

    def _reserve(self, requested):
        if not isinstance(requested, Usage):
            raise TypeError("reservation must be Usage")
        with self._lock:
            self._check_locked(requested)
            self._reserved = Usage(self._reserved.tokens + requested.tokens, self._reserved.cost + requested.cost)

    def _settle(self, reservation, actual):
        with self._lock:
            self._reserved = Usage(self._reserved.tokens - reservation.tokens, self._reserved.cost - reservation.cost)
            self._used = Usage(self._used.tokens + actual.tokens, self._used.cost + actual.cost)

    def run(self, operation, *args, reservation, meter, **kwargs):
        """Invoke once with atomic reservation; meter(result) must return Usage."""
        if not callable(operation) or not callable(meter):
            raise TypeError("operation and meter must be callable")
        self._reserve(reservation)
        actual = None
        try:
            result = operation(*args, **kwargs)
            actual = meter(result)
            if not isinstance(actual, Usage):
                actual = None
                raise TypeError("meter must return Usage")
        finally:
            self._settle(reservation, reservation if actual is None else actual)
        self.check()
        return result


_CURRENT = ContextVar("whisper_ai_budget", default=None)


@contextmanager
def budget(**limits):
    """Install one context-local Budget, restoring the outer budget on all exits."""
    guard = Budget(**limits)
    token = _CURRENT.set(guard)
    try:
        guard.check()
        yield guard
        guard.check()
    finally:
        _CURRENT.reset(token)


def current_budget():
    return _CURRENT.get()


def record_usage(tokens=0, cost=0):
    guard = current_budget()
    if guard is None:
        raise RuntimeError("no active AI budget")
    return guard.charge(tokens, cost)


def budgeted_handler(handler, *, guard, estimate, meter):
    """AskRuntime handler adapter with explicit request bounds and response usage.

    estimate(prompt, options) -> Usage upper bound;
    meter(prompt, options, response) -> Usage actual usage.
    """
    if not isinstance(guard, Budget) or not all(callable(fn) for fn in (handler, estimate, meter)):
        raise TypeError("guard must be Budget and all handlers/meters must be callable")

    def invoke(prompt, options):
        return guard.run(handler, prompt, options, reservation=estimate(prompt, options),
                         meter=lambda response: meter(prompt, options, response))
    return invoke


EXPORTS = {name: globals()[name] for name in __all__}


def main():
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v03" / "test_whisp_350_budget.py"), "-q"])
    if result == 0:
        print("WHISP350_BUDGET_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
