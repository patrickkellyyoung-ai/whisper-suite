"""ATLAS-211 acceptance tests: memory-pressure admission controller."""

import threading

import pytest

from atlas.memory.pressure import (
    DecisionKind,
    MemoryRequest,
    PressureController,
    RejectReason,
)

MiB = 1024 * 1024


def make_controller(total=100, safety=10, overhead=5):
    return PressureController(
        total_bytes=total * MiB, safety_bytes=safety * MiB, overhead_bytes=overhead * MiB
    )


def test_admit_within_budget_books_exact_bytes():
    ctl = make_controller()
    decision = ctl.admit(MemoryRequest("r1", "tiny", peak_bytes=10 * MiB))
    assert decision.kind is DecisionKind.ADMIT
    assert ctl.free_bytes() == (100 - 10 - 5 - 10) * MiB
    assert ctl.check_invariants()


def test_oversized_context_rejected_before_any_allocation():
    """Acceptance: oversized context fails safely before OOM."""
    ctl = make_controller()
    ctl.admit(MemoryRequest("live", "tiny", peak_bytes=20 * MiB))
    before = ctl.snapshot()
    decision = ctl.admit(
        MemoryRequest("huge", "tiny", peak_bytes=500 * MiB, context_tokens=10**9)
    )
    assert decision.kind is DecisionKind.REJECT
    assert decision.reason is RejectReason.OVERSIZED
    after = ctl.snapshot()
    assert after["active_bytes"] == before["active_bytes"]
    assert after["active_requests"] == before["active_requests"]
    assert ctl.check_invariants()


def test_request_larger_than_allocatable_after_eviction_is_queued_not_rejected():
    ctl = make_controller(total=60, safety=10, overhead=0)
    ctl.register_model("busy", 30 * MiB)
    ctl.admit(MemoryRequest("a", "busy", peak_bytes=10 * MiB))
    # 25 MiB fits the 60-10=50 ceiling only if busy could go - it cannot (live).
    decision = ctl.admit(MemoryRequest("b", "other", peak_bytes=25 * MiB))
    assert decision.kind is DecisionKind.QUEUE
    assert "busy" in ctl.resident_models(), "live model must never be evicted"
    assert ctl.check_invariants()


def test_evicts_idle_lru_first_and_never_active():
    ctl = PressureController(total_bytes=100 * MiB, safety_bytes=10 * MiB)
    ctl.register_model("old-idle", 40 * MiB)
    ctl.register_model("new-idle", 20 * MiB)
    ctl.register_model("busy", 0)
    ctl.admit(MemoryRequest("live", "busy", peak_bytes=5 * MiB))
    decision = ctl.admit(MemoryRequest("needy", "tiny", peak_bytes=30 * MiB))
    assert decision.kind is DecisionKind.EVICT_AND_ADMIT
    assert decision.evicted_models == ["old-idle"], "LRU idle evicted first"
    assert "busy" in ctl.resident_models()
    assert "new-idle" in ctl.resident_models(), "enough freed by the first eviction"
    assert ctl.check_invariants()


def test_cold_load_bytes_count_toward_admission():
    ctl = PressureController(total_bytes=100 * MiB, safety_bytes=10 * MiB)
    decision = ctl.admit(
        MemoryRequest("cold", "llama", peak_bytes=10 * MiB, load_bytes=70 * MiB)
    )
    assert decision.kind is DecisionKind.ADMIT
    assert ctl.free_bytes() == (100 - 10 - 70 - 10) * MiB
    assert "llama" in ctl.resident_models()


def test_queue_promotes_on_release_in_priority_order():
    ctl = PressureController(total_bytes=50 * MiB, safety_bytes=5 * MiB)
    ctl.admit(MemoryRequest("a", "m", peak_bytes=42 * MiB))
    ctl.admit(MemoryRequest("low", "m", peak_bytes=5 * MiB, priority=0))
    ctl.admit(MemoryRequest("high", "m", peak_bytes=5 * MiB, priority=10))
    assert ctl.enqueue_order() == ["high", "low"]
    release = ctl.release("a")
    assert release.promoted == ["high", "low"]
    assert sorted(ctl.snapshot()["active_requests"]) == ["high", "low"]
    assert ctl.check_invariants()


def test_head_of_line_blocking_is_deliberate():
    ctl = PressureController(total_bytes=50 * MiB, safety_bytes=5 * MiB)
    ctl.admit(MemoryRequest("a", "m", peak_bytes=30 * MiB))
    ctl.admit(MemoryRequest("big", "m", peak_bytes=20 * MiB))
    ctl.admit(MemoryRequest("small", "m", peak_bytes=1 * MiB))
    # 15 MiB is free and "small" would fit, but strict fairness keeps it
    # queued behind "big" - no bypassing the head of the queue.
    assert ctl.enqueue_order() == ["big", "small"]
    assert "small" not in ctl.snapshot()["active_requests"]
    release = ctl.release("a")
    # 45 MiB free after release: big promotes, then small fits too.
    assert release.promoted == ["big", "small"]


def test_pressure_levels_follow_free_fraction():
    ctl = make_controller()
    assert ctl.pressure_level() == "low"
    ctl.admit(MemoryRequest("x", "m", peak_bytes=50 * MiB))
    assert ctl.pressure_level() == "normal"
    ctl.admit(MemoryRequest("y", "m", peak_bytes=20 * MiB))
    assert ctl.pressure_level() == "high"
    ctl.admit(MemoryRequest("z", "m", peak_bytes=10 * MiB))
    assert ctl.pressure_level() == "critical"
    assert ctl.check_invariants()


def test_duplicate_and_unknown_release_rejected():
    ctl = make_controller()
    ctl.admit(MemoryRequest("r", "m", peak_bytes=1 * MiB))
    with pytest.raises(ValueError):
        ctl.admit(MemoryRequest("r", "m", peak_bytes=1 * MiB))
    with pytest.raises(KeyError):
        ctl.release("no-such-request")


def test_invalid_requests_and_budgets_rejected():
    with pytest.raises(ValueError):
        MemoryRequest("", "m", peak_bytes=1)
    with pytest.raises(ValueError):
        MemoryRequest("r", "m", peak_bytes=-1)
    with pytest.raises(TypeError):
        MemoryRequest("r", "m", peak_bytes=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PressureController(total_bytes=10, safety_bytes=10)
    with pytest.raises(ValueError):
        PressureController(total_bytes=-5)


def test_invariant_holds_under_concurrent_admissions():
    ctl = PressureController(total_bytes=64 * MiB, safety_bytes=4 * MiB)
    errors = []

    def worker(n):
        try:
            for i in range(25):
                req = MemoryRequest(f"w{n}-{i}", "m", peak_bytes=1 * MiB)
                decision = ctl.admit(req)
                if decision.admitted:
                    assert ctl.check_invariants()
                    ctl.release(req.request_id)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(t.is_alive() for t in threads)
    assert errors == []
    assert ctl.check_invariants()
    assert ctl.snapshot()["active_requests"] == []
