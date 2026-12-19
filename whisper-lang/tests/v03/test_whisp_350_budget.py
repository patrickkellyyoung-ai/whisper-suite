"""Real metered calls, atomic concurrency, deadline waits and runtime integration."""
import sys
from pathlib import Path
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from whisper_lang.ai.budget import Budget, BudgetExceeded, Usage, budget, budgeted_handler, current_budget, record_usage


def test_tokens_decimal_cost_limits_and_actual_overage_are_not_hidden():
    guard = Budget(max_tokens=3, max_cost="0.3")
    guard.charge(1, "0.1")
    guard.charge(2, "0.2")
    assert guard.usage == Usage(3, Decimal("0.3"))
    with pytest.raises(BudgetExceeded) as error:
        guard.charge(1)
    assert error.value.dimension == "tokens" and guard.usage.tokens == 4
    with pytest.raises(BudgetExceeded, match="cost"):
        Budget(max_cost="0.1").charge(cost="0.2")


def test_reservations_prevent_provider_calls_and_settle_actual_refunds():
    called = []
    guard = Budget(max_tokens=5, max_cost="0.5")
    def provider():
        called.append(True)
        return "actual response"
    assert guard.run(provider, reservation=Usage(4, "0.4"), meter=lambda _: Usage(2, "0.2")) == "actual response"
    assert guard.usage == Usage(2, "0.2") and guard.reserved == Usage()
    with pytest.raises(BudgetExceeded):
        guard.run(provider, reservation=Usage(4), meter=lambda _: Usage(4))
    assert called == [True]
    assert guard.run(provider, reservation=Usage(3), meter=lambda _: Usage(3)) == "actual response"


def test_failed_or_invalid_meter_calls_consume_reservation_without_masking_error():
    guard = Budget(max_tokens=5)
    def fail():
        raise LookupError("provider failure")
    with pytest.raises(LookupError, match="provider failure"):
        guard.run(fail, reservation=Usage(2), meter=lambda _: Usage())
    assert guard.usage.tokens == 2 and guard.reserved == Usage()
    with pytest.raises(TypeError, match="meter must return"):
        guard.run(lambda: "real", reservation=Usage(1), meter=lambda _: None)
    assert guard.usage.tokens == 3
    with pytest.raises(BudgetExceeded):
        guard.run(lambda: "overrun", reservation=Usage(2), meter=lambda _: Usage(3))
    assert guard.usage.tokens == 6 and guard.reserved == Usage()


def test_competing_calls_share_atomic_reservations():
    guard = Budget(max_tokens=4)
    entered, release = threading.Event(), threading.Event()
    def blocked():
        entered.set()
        assert release.wait(3)
        return "done"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(guard.run, blocked, reservation=Usage(4), meter=lambda _: Usage(2))
        try:
            assert entered.wait(3)
            with pytest.raises(BudgetExceeded):
                guard.run(lambda: "must not execute", reservation=Usage(1), meter=lambda _: Usage(1))
        finally:
            release.set()
        assert first.result(timeout=3) == "done"
    assert guard.usage.tokens == 2 and guard.reserved.tokens == 0


def test_real_deadline_withholds_completed_result_and_counts_usage():
    guard = Budget(timeout=0.01)
    with pytest.raises(BudgetExceeded) as error:
        guard.run(lambda: time.sleep(0.03), reservation=Usage(1), meter=lambda _: Usage(1))
    assert error.value.dimension == "latency" and guard.usage.tokens == 1
    with pytest.raises(BudgetExceeded):
        Budget(timeout=0).check()


def test_context_restoration_thread_isolation_and_actual_ask_runtime_adapter():
    from whisper_lang.ai.ask_runtime import AskRuntime
    assert current_budget() is None
    with budget(max_tokens=3) as outer:
        record_usage(1)
        with budget(max_tokens=1) as inner:
            record_usage(1)
            assert current_budget() is inner
        assert current_budget() is outer
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(current_budget).result() is None
    assert current_budget() is None
    with pytest.raises(RuntimeError, match="no active"):
        record_usage(1)
    guard = Budget(max_tokens=4)
    calls = []
    def handler(prompt, options):
        calls.append(prompt)
        return prompt.upper()
    runtime = AskRuntime(handler=budgeted_handler(handler, guard=guard,
                         estimate=lambda p, o: Usage(3), meter=lambda p, o, r: Usage(2)))
    assert runtime.ask("hello").text == "HELLO"
    blocked = runtime.ask("again")
    assert not blocked.ok and "budget exceeded" in blocked.error and calls == ["hello"]


def test_invalid_limits_and_clock_rollback_are_explicit():
    for kwargs in ({}, {"max_tokens": True}, {"max_tokens": -1}, {"max_cost": "NaN"},
                   {"max_cost": float("inf")}, {"timeout": -1}, {"timeout": True}):
        with pytest.raises(ValueError):
            Budget(**kwargs)
    values = iter([10, 9])
    guard = Budget(max_tokens=1, clock=lambda: next(values))
    with pytest.raises(ValueError, match="backwards"):
        guard.check()
