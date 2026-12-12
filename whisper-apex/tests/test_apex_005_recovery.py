"""APEX-005: acceptance test for RecoveryManager and run_with_recovery.

Acceptance test: pytest tests/test_apex_005_recovery.py triggers recovery on
temporary tool failure without infinite loops.
"""

import pytest

from apex.contracts import ApexError
from apex.runtime.recovery import (
    RecoveryManager,
    RecoveryPolicy,
    RecoveryResult,
    RecoveryError,
    run_with_recovery,
)


def test_recovery_manager_classifies_terminal():
    """Terminal errors should not be recovered from."""
    mgr = RecoveryManager()
    term = ApexError("ERR_TERM", "permanent failure", recoverable=False)
    result = mgr.recover(term)
    assert result.recovered is False
    assert result.escalated is False


def test_recovery_manager_classifies_recoverable():
    """Recoverable errors should be attempted with bounded retries."""
    mgr = RecoveryManager()
    rec = ApexError("ERR_RETRY", "flaky failure", recoverable=True)

    r1 = mgr.recover(rec)
    assert r1.recovered is False
    assert r1.escalated is False
    assert r1.attempt == 1

    r2 = mgr.recover(rec)
    assert r2.recovered is False
    assert r2.escalated is False  # budget not yet exhausted (max_retries=3)
    assert r2.attempt == 2

    # Third attempt: budget exhausted (attempt 3 >= max_retries=3) -> escalate
    r3 = mgr.recover(rec)
    assert r3.recovered is False
    assert r3.escalated is True
    assert r3.attempt == 3


def test_recovery_manager_exhausts_budget():
    """After max_retries the budget is exhausted and error is escalated."""
    mgr = RecoveryManager(RecoveryPolicy(max_retries=2))
    rec = ApexError("ERR_RETRY", "flaky failure", recoverable=True)

    # First attempt: not yet exhausted
    r1 = mgr.recover(rec)
    assert r1.recovered is False
    assert r1.escalated is False
    assert r1.attempt == 1

    # Second attempt: budget exhausted (>= max_retries)
    r2 = mgr.recover(rec)
    assert r2.recovered is False
    assert r2.escalated is True
    assert r2.attempt == 2


def test_run_with_recovery_succeeds_after_retry():
    """run_with_recovery should retry and succeed on second attempt."""
    attempts = {"count": 0}

    def func():
        attempts["count"] += 1
        if attempts["count"] < 2:
            raise ApexError("ERR_TEMP", "temporary", recoverable=True)
        return "ok"

    result = run_with_recovery(func)
    assert result == "ok"
    assert attempts["count"] == 2


def test_run_with_recovery_escalates():
    """run_with_recovery should raise RecoveryError after budget exhausted."""
    attempts = {"count": 0}

    def func():
        attempts["count"] += 1
        raise ApexError("ERR_TEMP", "temporary", recoverable=True)

    with pytest.raises(RecoveryError) as exc:
        run_with_recovery(func, policy=RecoveryPolicy(max_retries=2))

    assert attempts["count"] == 2  # 1 initial + 1 recover attempt that escalates
    assert exc.value.escalated is True


def test_run_with_recovery_never_loops_forever():
    """run_with_recovery must terminate even with persistent recoverable errors."""
    attempts = {"count": 0}

    def func():
        attempts["count"] += 1
        raise ApexError("ERR_TEMP", "temporary", recoverable=True)

    with pytest.raises(RecoveryError):
        run_with_recovery(func, policy=RecoveryPolicy(max_retries=1))

    # 1 initial call + 1 recover attempt that escalates = 2 total func calls
    assert attempts["count"] == 1  # func called once; recoverer decides to escalate


def test_run_with_recovery_escalates_on_first_calls():
    """When max_retries=0, the first recover attempt escalates immediately."""
    attempts = {"count": 0}

    def func():
        attempts["count"] += 1
        raise ApexError("ERR_TEMP", "temporary", recoverable=True)

    with pytest.raises(RecoveryError) as exc:
        run_with_recovery(func, policy=RecoveryPolicy(max_retries=0))

    assert attempts["count"] == 1  # func called once; recoverer escalates
    assert exc.value.escalated is True


def test_RecoveryResult_fields():
    """RecoveryResult has all expected fields."""
    r = RecoveryResult(
        attempt=3,
        ok=False,
        recovered=False,
        escalated=True,
        backoff_ms=500,
        last_error=None,
    )
    assert r.attempt == 3
    assert r.ok is False
    assert r.recovered is False
    assert r.escalated is True
    assert r.backoff_ms == 500
    assert r.last_error is None


def test_policy_defaults():
    """RecoveryPolicy defaults are sensible."""
    p = RecoveryPolicy()
    assert p.max_retries == 3
    assert p.initial_backoff_ms == 100
    assert p.backoff_multiplier == 2.0
    assert p.max_backoff_ms == 5000
    assert p.escalate_after_retries is True


def test_backoff_capped():
    """Backoff should be capped at max_backoff_ms."""
    mgr = RecoveryManager(RecoveryPolicy(initial_backoff_ms=10000, max_backoff_ms=500))
    r1 = mgr.recover(ApexError("E", "x", recoverable=True))
    r2 = mgr.recover(ApexError("E", "x", recoverable=True))
    # attempt 1: raw 10000, capped to 500
    # attempt 2: raw 20000, capped to 500
    assert r1.backoff_ms == 500
    assert r2.backoff_ms == 500


def test_RecoveryError_escalated():
    """RecoveryError carries the escalated flag."""
    err = RecoveryError("ERR", "msg", recoverable=False, escalated=True)
    assert err.escalated is True
    assert err.code == "ERR"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
