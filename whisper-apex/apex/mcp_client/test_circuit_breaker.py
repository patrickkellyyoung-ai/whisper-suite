"""Tests for MCP retry backoff and circuit breaker (APEX2-047)."""

import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import circuit_breaker as cb  # noqa: E402


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Flaky:
    """Fails ``fail_times`` times, then returns ``value``."""

    def __init__(self, fail_times: int, value: str = "ok", exc: type = ConnectionError) -> None:
        self.fail_times = fail_times
        self.value = value
        self.exc = exc
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.exc(f"fail #{self.calls}")
        return self.value


def _sleeps():
    recorded = []
    return recorded, recorded.append


# ---- BackoffPolicy -------------------------------------------------------

def test_delay_grows_exponentially():
    p = cb.BackoffPolicy(base_delay=1.0, factor=2.0, max_delay=100.0)
    assert [p.delay_for(i) for i in range(4)] == [1.0, 2.0, 4.0, 8.0]


def test_delay_is_capped_at_max():
    p = cb.BackoffPolicy(base_delay=1.0, factor=10.0, max_delay=5.0)
    assert p.delay_for(3) == 5.0


def test_jitter_stays_within_band():
    p = cb.BackoffPolicy(base_delay=1.0, factor=1.0, max_delay=10.0, jitter=0.5)
    rng = random.Random(42)
    for _ in range(200):
        d = p.delay_for(0, rng)
        assert 0.5 <= d <= 1.5


def test_jitter_ignored_without_rng():
    p = cb.BackoffPolicy(base_delay=2.0, factor=1.0, jitter=0.9)
    assert p.delay_for(0) == 2.0


def test_policy_rejects_zero_attempts():
    with pytest.raises(ValueError):
        cb.BackoffPolicy(max_attempts=0)


def test_policy_rejects_negative_delay():
    with pytest.raises(ValueError):
        cb.BackoffPolicy(base_delay=-1)


def test_policy_rejects_shrinking_factor():
    with pytest.raises(ValueError):
        cb.BackoffPolicy(factor=0.5)


def test_policy_rejects_bad_jitter():
    with pytest.raises(ValueError):
        cb.BackoffPolicy(jitter=1.5)


# ---- CircuitBreaker ------------------------------------------------------

def test_breaker_starts_closed_and_allows():
    b = cb.CircuitBreaker(clock=FakeClock())
    assert b.state == cb.CLOSED
    assert b.allow()


def test_breaker_opens_at_threshold():
    b = cb.CircuitBreaker(failure_threshold=3, clock=FakeClock())
    b.record_failure()
    b.record_failure()
    assert b.state == cb.CLOSED
    b.record_failure()
    assert b.state == cb.OPEN
    assert not b.allow()


def test_success_resets_failure_count():
    b = cb.CircuitBreaker(failure_threshold=3, clock=FakeClock())
    b.record_failure()
    b.record_failure()
    b.record_success()
    assert b.consecutive_failures == 0
    b.record_failure()
    assert b.state == cb.CLOSED


def test_open_moves_to_half_open_after_timeout():
    clock = FakeClock()
    b = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=10.0, clock=clock)
    b.record_failure()
    clock.advance(9.9)
    assert b.state == cb.OPEN
    clock.advance(0.1)
    assert b.state == cb.HALF_OPEN


def test_half_open_admits_only_one_probe():
    clock = FakeClock()
    b = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=clock)
    b.record_failure()
    clock.advance(5.0)
    assert b.allow() is True
    assert b.allow() is False


def test_probe_success_closes_breaker():
    clock = FakeClock()
    b = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=clock)
    b.record_failure()
    clock.advance(5.0)
    assert b.allow()
    b.record_success()
    assert b.state == cb.CLOSED
    assert b.allow()


def test_probe_failure_reopens_breaker():
    clock = FakeClock()
    b = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=clock)
    b.record_failure()
    clock.advance(5.0)
    assert b.allow()
    b.record_failure()
    assert b.state == cb.OPEN
    clock.advance(4.0)
    assert b.state == cb.OPEN
    clock.advance(1.0)
    assert b.state == cb.HALF_OPEN


def test_breaker_rejects_bad_threshold():
    with pytest.raises(ValueError):
        cb.CircuitBreaker(failure_threshold=0)


def test_breaker_rejects_negative_timeout():
    with pytest.raises(ValueError):
        cb.CircuitBreaker(recovery_timeout=-1)


# ---- retry_with_backoff --------------------------------------------------

def test_first_try_success_no_sleep():
    recorded, sleep = _sleeps()
    result = cb.retry_with_backoff(Flaky(0), sleep=sleep)
    assert result == "ok"
    assert recorded == []


def test_retries_until_success_with_backoff_delays():
    recorded, sleep = _sleeps()
    policy = cb.BackoffPolicy(max_attempts=5, base_delay=1.0, factor=2.0, max_delay=100.0)
    fn = Flaky(3)
    assert cb.retry_with_backoff(fn, policy=policy, sleep=sleep) == "ok"
    assert fn.calls == 4
    assert recorded == [1.0, 2.0, 4.0]


def test_exhaustion_raises_with_last_error():
    recorded, sleep = _sleeps()
    policy = cb.BackoffPolicy(max_attempts=3, base_delay=0.0)
    fn = Flaky(10)
    with pytest.raises(cb.RetryExhaustedError) as info:
        cb.retry_with_backoff(fn, policy=policy, sleep=sleep)
    assert info.value.attempts == 3
    assert isinstance(info.value.last_error, ConnectionError)
    assert fn.calls == 3
    assert len(recorded) == 2  # no sleep after the final failure


def test_non_retryable_error_propagates_immediately():
    recorded, sleep = _sleeps()
    fn = Flaky(5, exc=ValueError)
    with pytest.raises(ValueError):
        cb.retry_with_backoff(
            fn, sleep=sleep, retry_on=(ConnectionError,)
        )
    assert fn.calls == 1
    assert recorded == []


def test_breaker_opens_mid_retry_and_refuses():
    clock = FakeClock()
    breaker = cb.CircuitBreaker(failure_threshold=2, recovery_timeout=60.0, clock=clock)
    policy = cb.BackoffPolicy(max_attempts=5, base_delay=0.0)
    fn = Flaky(10)
    with pytest.raises(cb.CircuitOpenError):
        cb.retry_with_backoff(fn, policy=policy, breaker=breaker, sleep=lambda s: None)
    assert fn.calls == 2
    assert breaker.state == cb.OPEN


def test_open_breaker_blocks_all_calls():
    clock = FakeClock()
    breaker = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=60.0, clock=clock)
    breaker.record_failure()
    fn = Flaky(0)
    with pytest.raises(cb.CircuitOpenError):
        cb.retry_with_backoff(fn, breaker=breaker, sleep=lambda s: None)
    assert fn.calls == 0


def test_success_through_breaker_keeps_it_closed():
    clock = FakeClock()
    breaker = cb.CircuitBreaker(failure_threshold=2, clock=clock)
    policy = cb.BackoffPolicy(max_attempts=5, base_delay=0.0)
    assert cb.retry_with_backoff(Flaky(1), policy=policy, breaker=breaker, sleep=lambda s: None) == "ok"
    assert breaker.state == cb.CLOSED
    assert breaker.consecutive_failures == 0


def test_half_open_probe_recovers_then_succeeds():
    clock = FakeClock()
    breaker = cb.CircuitBreaker(failure_threshold=1, recovery_timeout=5.0, clock=clock)
    breaker.record_failure()
    clock.advance(5.0)
    fn = Flaky(0, value="back")
    assert cb.retry_with_backoff(fn, breaker=breaker, sleep=lambda s: None) == "back"
    assert breaker.state == cb.CLOSED


def test_single_attempt_policy_never_sleeps():
    recorded, sleep = _sleeps()
    with pytest.raises(cb.RetryExhaustedError):
        cb.retry_with_backoff(
            Flaky(1), policy=cb.BackoffPolicy(max_attempts=1), sleep=sleep
        )
    assert recorded == []


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-047-R2 PASS")
    raise SystemExit(code)
