import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.limits import ExecutionGuard, ExecutionLimits, LimitExceeded


def test_infinite_real_recursion_is_typed_and_unwinds_all_frames():
    guard = ExecutionGuard(ExecutionLimits(max_depth=12))

    def recurse():
        return guard.call(recurse)

    with pytest.raises(LimitExceeded) as caught:
        guard.call(recurse)
    error = caught.value
    assert error.code == "STACK_DEPTH_LIMIT" and error.limit == 12
    assert error.observed == 13 and error.frames == ("recurse",) * 13
    assert guard.frames == () and guard.steps == 12
    with pytest.raises(LimitExceeded) as repeated:
        guard.step()
    assert repeated.value.code == "STACK_DEPTH_LIMIT"


def test_infinite_execution_loop_stops_before_over_budget_body():
    guard = ExecutionGuard(ExecutionLimits(max_steps=17))
    performed = []
    with pytest.raises(LimitExceeded) as caught:
        while True:
            guard.step()
            performed.append(len(performed))
    assert caught.value.code == "STEP_LIMIT"
    assert caught.value.limit == 17 and caught.value.observed == 18
    assert performed == list(range(17)) and caught.value.frames == ()


def test_nested_work_shares_step_budget_instead_of_resetting_on_return():
    guard = ExecutionGuard(ExecutionLimits(max_steps=8))

    def work():
        guard.step(3)
        return 7

    assert guard.call(work) == 7
    assert guard.call(work) == 7
    with pytest.raises(LimitExceeded) as caught:
        guard.call(work)
    assert caught.value.code == "STEP_LIMIT" and guard.frames == ()
    assert caught.value.observed == 9


def test_finite_recursion_and_user_exception_preserve_existing_behavior():
    guard = ExecutionGuard(ExecutionLimits(max_depth=8))

    def factorial(n):
        if n <= 1:
            return 1
        return n * guard.call(factorial, n - 1)

    assert guard.call(factorial, 7) == 5040 and guard.frames == ()
    failure = ValueError("guest arithmetic failure")

    def fail():
        raise failure

    with pytest.raises(ValueError) as caught:
        guard.call(fail)
    assert caught.value is failure and guard.frames == ()
    assert guard.call(factorial, 3) == 6


def test_high_guest_limit_still_protects_real_host_stack_without_global_changes():
    original = sys.getrecursionlimit()
    guard = ExecutionGuard(ExecutionLimits(max_depth=10_000))

    def recurse():
        return guard.call(recurse)

    with pytest.raises(LimitExceeded) as caught:
        guard.call(recurse)
    assert caught.value.code == "HOST_STACK_LIMIT"
    assert caught.value.observed >= caught.value.limit
    assert guard.frames == () and sys.getrecursionlimit() == original


def test_guest_frame_trace_survives_unwind_and_fresh_execution_is_independent():
    guard = ExecutionGuard(ExecutionLimits(max_steps=2))
    with pytest.raises(LimitExceeded) as caught:
        with guard.frame("main"):
            with guard.frame("helper"):
                guard.step()
    assert caught.value.frames == ("main", "helper")
    assert guard.frames == ()
    fresh = ExecutionGuard(ExecutionLimits(max_steps=2))
    assert fresh.call(lambda: 42) == 42


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_limits_and_step_counts_cannot_bypass_accounting(value):
    with pytest.raises(ValueError):
        ExecutionLimits(max_depth=value)
    with pytest.raises(ValueError):
        ExecutionLimits(max_steps=value)
    guard = ExecutionGuard()
    with pytest.raises(ValueError):
        guard.step(value)
    assert guard.call(lambda: "still usable") == "still usable"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_075_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
