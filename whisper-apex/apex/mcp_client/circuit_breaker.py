"""Retry with exponential backoff and a circuit breaker for MCP connections (APEX2-047).

``CircuitBreaker`` tracks consecutive failures and moves between three states:

* CLOSED    - calls pass through; failures are counted.
* OPEN      - calls are refused until ``recovery_timeout`` seconds have passed.
* HALF_OPEN - one probe call is allowed; success closes the breaker, failure
              re-opens it.

``retry_with_backoff`` wraps a connect callable. It waits
``base_delay * factor ** attempt`` (capped at ``max_delay``), adds optional
jitter from an injected random source, and consults the breaker before every
attempt. Clock and sleep are injected so behaviour is deterministic in tests.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when a call is refused because the breaker is open."""


class RetryExhaustedError(RuntimeError):
    """Raised when every attempt failed. ``last_error`` holds the final exception."""

    def __init__(self, attempts: int, last_error: BaseException) -> None:
        super().__init__(f"gave up after {attempts} attempt(s): {last_error}")
        self.attempts = attempts
        self.last_error = last_error


@dataclass(frozen=True)
class BackoffPolicy:
    max_attempts: int = 5
    base_delay: float = 0.5
    factor: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.0  # fraction of the delay, 0.0 disables jitter

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if self.base_delay < 0 or self.max_delay < 0:
            raise ValueError("delays must be non-negative")
        if self.factor < 1.0:
            raise ValueError("factor must be >= 1.0")
        if not 0.0 <= self.jitter <= 1.0:
            raise ValueError("jitter must be within [0, 1]")

    def delay_for(self, attempt: int, rng: random.Random | None = None) -> float:
        """Delay before retry number ``attempt`` (0-based: first retry is 0)."""
        raw = self.base_delay * (self.factor ** attempt)
        capped = min(raw, self.max_delay)
        if self.jitter and rng is not None:
            spread = capped * self.jitter
            capped = capped + rng.uniform(-spread, spread)
        return max(0.0, min(capped, self.max_delay))


class CircuitBreaker:
    """Three-state breaker keyed on consecutive failures."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout must be non-negative")
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self._state = CLOSED
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    @property
    def state(self) -> str:
        """Current state, moving OPEN -> HALF_OPEN once the timeout has elapsed."""
        if self._state == OPEN and self._opened_at is not None:
            if self._clock() - self._opened_at >= self.recovery_timeout:
                self._state = HALF_OPEN
                self._probe_in_flight = False
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._failures

    def allow(self) -> bool:
        """Return True if a call may proceed now. In HALF_OPEN only one probe is let through."""
        state = self.state
        if state == CLOSED:
            return True
        if state == HALF_OPEN:
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True
        return False

    def record_success(self) -> None:
        self._failures = 0
        self._state = CLOSED
        self._opened_at = None
        self._probe_in_flight = False

    def record_failure(self) -> None:
        self._probe_in_flight = False
        if self.state == HALF_OPEN:
            self._trip()
            return
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._trip()

    def _trip(self) -> None:
        self._state = OPEN
        self._opened_at = self._clock()
        self._failures = max(self._failures, self.failure_threshold)


def retry_with_backoff(
    connect: Callable[[], T],
    policy: BackoffPolicy = BackoffPolicy(),
    breaker: CircuitBreaker | None = None,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
) -> T:
    """Call ``connect`` until it succeeds, backing off between failures.

    Raises ``CircuitOpenError`` if the breaker refuses an attempt, and
    ``RetryExhaustedError`` once ``policy.max_attempts`` attempts have failed.
    Exceptions outside ``retry_on`` propagate immediately without retry.
    """
    last: BaseException | None = None
    for attempt in range(policy.max_attempts):
        if breaker is not None and not breaker.allow():
            raise CircuitOpenError(f"circuit open; refusing attempt {attempt + 1}")
        try:
            result = connect()
        except retry_on as exc:  # noqa: PERF203 - explicit per-attempt handling
            last = exc
            if breaker is not None:
                breaker.record_failure()
            if attempt + 1 < policy.max_attempts:
                sleep(policy.delay_for(attempt, rng))
            continue
        if breaker is not None:
            breaker.record_success()
        return result
    assert last is not None
    raise RetryExhaustedError(policy.max_attempts, last)
