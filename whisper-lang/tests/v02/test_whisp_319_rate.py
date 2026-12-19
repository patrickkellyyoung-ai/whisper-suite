import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.rate_lib import RateError, RateTimeout, TokenBucket, backoff_delay, retry


def test_burst_fractional_refill_and_capacity_do_not_accumulate_unbounded_tokens():
    now = [100.0]
    bucket = TokenBucket(rate=2, capacity=3, clock=lambda: now[0])
    assert bucket.try_acquire(2) and bucket.try_acquire(1)
    assert not bucket.try_acquire(1)
    now[0] += 0.25
    assert bucket.retry_after(1) == pytest.approx(0.25)
    assert bucket.try_acquire(0.5) and not bucket.try_acquire(0.5)
    now[0] += 100
    assert bucket.try_acquire(3) and not bucket.try_acquire(1)


def test_controlled_blocking_wait_and_timeout_never_consume_partial_tokens():
    now, waits = [100.0], []

    def sleep(delay):
        waits.append(delay)
        now[0] += delay

    bucket = TokenBucket(2, 1, clock=lambda: now[0], sleep=sleep)
    bucket.acquire(timeout=0)
    with pytest.raises(RateTimeout):
        bucket.acquire(timeout=0.2)
    assert waits == pytest.approx([0.2])
    bucket.acquire(timeout=1)
    assert waits == pytest.approx([0.2, 0.3])
    assert not bucket.try_acquire()


def test_real_monotonic_wait_refills_and_oversized_request_fails():
    bucket = TokenBucket(50, 1)
    bucket.acquire()
    started = time.monotonic()
    bucket.acquire(timeout=1)
    assert time.monotonic() - started >= 0.015
    with pytest.raises(RateError) as error:
        bucket.try_acquire(2)
    assert error.value.code == "REQUEST_TOO_LARGE"


def test_real_threads_cannot_overdraw_a_shared_burst():
    bucket = TokenBucket(1e-9, 10)
    with ThreadPoolExecutor(max_workers=8) as pool:
        acquired = list(pool.map(lambda _: bucket.try_acquire(), range(64)))
    assert sum(acquired) == 10


def test_capped_exponential_full_jitter_and_large_attempt_do_not_overflow():
    assert [backoff_delay(i, base=1, cap=5, jitter=False) for i in range(5)] == [1, 2, 4, 5, 5]
    assert backoff_delay(2, base=1, cap=5, random_fn=lambda: 0.25) == 1
    assert backoff_delay(1_000_000, base=1e-300, cap=1e300, jitter=False) == 1e300
    with pytest.raises(RateError):
        backoff_delay(1, random_fn=lambda: 1.1)


def test_retry_only_classified_errors_returns_real_result_and_does_not_sleep_after_success():
    calls, waits = [], []

    def operation():
        calls.append(len(calls))
        if len(calls) < 3:
            raise TimeoutError("transient timeout")
        return {"answer": 6 * 7}

    assert retry(operation, attempts=4, base=0.1, cap=1, jitter=False, sleep=waits.append) == {"answer": 42}
    assert len(calls) == 3 and waits == pytest.approx([0.1, 0.2])
    assert retry(lambda: False, sleep=waits.append) is False
    assert waits == pytest.approx([0.1, 0.2])


def test_exhaustion_rethrows_actual_exception_and_unclassified_failure_is_not_retried():
    failure, calls, waits = TimeoutError("persistent timeout"), [], []

    def operation():
        calls.append(1)
        raise failure

    with pytest.raises(TimeoutError) as error:
        retry(operation, attempts=2, jitter=False, sleep=waits.append)
    assert error.value is failure and len(calls) == 2 and waits == [0.1]
    invalid, calls = ValueError("bad input"), []

    def invalid_operation():
        calls.append(1)
        raise invalid

    with pytest.raises(ValueError) as error:
        retry(invalid_operation, attempts=3, sleep=waits.append)
    assert error.value is invalid and len(calls) == 1 and waits == [0.1]


def test_invalid_config_and_clock_rollback_are_explicit():
    now = [100.0]
    bucket = TokenBucket(1, 1, clock=lambda: now[0])
    now[0] = 99
    with pytest.raises(RateError) as error:
        bucket.try_acquire()
    assert error.value.code == "CLOCK_ROLLBACK"
    for attempts in (0, -1, True):
        with pytest.raises(RateError):
            retry(lambda: 42, attempts=attempts)
    with pytest.raises(RateError):
        retry(lambda: 42, retry_on=(Exception,))
    with pytest.raises(RateError):
        TokenBucket(float("inf"), 1)


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_319_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
