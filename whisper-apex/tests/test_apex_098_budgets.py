"""APEX-098: time / token / tool-call resource budgeting.

Pass token: ``APEX-098 PASS`` (printed when run directly).
"""
import copy
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, GenerationResponse  # noqa: E402
from apex.runtime.budgets import (  # noqa: E402
    COMPLETION_TOKENS, EXHAUSTED, OK, PROMPT_TOKENS, TIME, TOKENS, TOOL_CALLS, WARN,
    BudgetExceededError, BudgetLimits, ResourceBudget,
)


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def budget(clock=None, **limits):
    return ResourceBudget(BudgetLimits(**limits), clock=clock or Clock())


def raises_budget(resource, fn):
    with pytest.raises(BudgetExceededError) as ei:
        fn()
    assert ei.value.resource == resource and ei.value.code == "BUDGET_EXCEEDED" and not ei.value.recoverable
    return ei.value


# ------------------------------------------------------------------ limits validation
@pytest.mark.parametrize("kw", [
    {"max_tokens": -1}, {"max_tokens": 1.5}, {"max_tokens": True}, {"max_tool_calls": "3"}, {"max_seconds": -0.1},
    {"max_seconds": True}, {"max_seconds": float("nan")}, {"per_tool_calls": {"": 1}}, {"per_tool_calls": {"x": -1}},
    {"per_tool_calls": {"x": None}}, {"warn_fraction": 0}, {"warn_fraction": 1.5}, {"max_prompt_tokens": -5},
])
def test_invalid_limits_are_rejected(kw):
    with pytest.raises(ApexError) as ei:
        BudgetLimits(**kw)
    assert ei.value.code == "INVALID_BUDGET"


def test_zero_limits_are_valid_and_mean_nothing_allowed():
    b = budget(max_tool_calls=0, max_tokens=0)
    raises_budget(TOOL_CALLS, lambda: b.reserve_tool_call("x"))
    raises_budget(TOKENS, lambda: b.ensure_can(completion_tokens=1))
    assert b.usage().tool_calls == 0


def test_unlimited_budget_never_raises():
    b = budget()
    for _ in range(1000):
        b.reserve_tool_call("t")
    b.charge_tokens(10**9, 10**9)
    b.clock = None
    assert b.clamp_max_tokens(123456) == 123456
    assert b.deadline_timeout(7.5) == 7.5 and b.deadline_timeout() is None and b.time_remaining() is None
    b.check()
    assert b.remaining() == {} and b.status() == {}


# ------------------------------------------------------------------ tool calls
def test_tool_call_limit_allows_exactly_n_then_raises_without_changing_state():
    b = budget(max_tool_calls=3)
    assert [b.reserve_tool_call("a"), b.reserve_tool_call("b"), b.reserve_tool_call("a")] == [1, 2, 3]
    err = raises_budget(TOOL_CALLS, lambda: b.reserve_tool_call("a"))
    assert (err.limit, err.used, err.requested) == (3, 3, 1)
    u = b.usage()
    assert u.tool_calls == 3 and u.per_tool_calls == {"a": 2, "b": 1}, "a rejected call must not be counted"


def test_per_tool_limits_are_independent_of_the_total():
    b = budget(max_tool_calls=10, per_tool_calls={"shell": 1, "read": 2})
    b.reserve_tool_call("shell")
    raises_budget("tool_calls:shell", lambda: b.reserve_tool_call("shell"))
    b.reserve_tool_call("read")
    b.reserve_tool_call("read")
    raises_budget("tool_calls:read", lambda: b.reserve_tool_call("read"))
    for _ in range(5):
        b.reserve_tool_call("unlisted")  # no per-tool cap
    assert b.usage().tool_calls == 8
    assert b.remaining()["tool_calls:shell"] == 0 and b.remaining()["tool_calls"] == 2


def test_tool_call_context_manager_counts_failures_unless_refunded():
    b = budget(max_tool_calls=5)
    with b.tool_call("t"):
        pass
    with pytest.raises(RuntimeError):
        with b.tool_call("t"):
            raise RuntimeError("tool blew up")
    assert b.usage().tool_calls == 2, "a failed call still cost a call"
    with pytest.raises(RuntimeError):
        with b.tool_call("t", refund_on_error=True):
            raise RuntimeError("flaky")
    assert b.usage().tool_calls == 2 and b.usage().per_tool_calls == {"t": 2}
    with pytest.raises(ApexError):
        b.reserve_tool_call("")


def test_concurrent_reservations_never_exceed_the_limit():
    b = budget(max_tool_calls=300, per_tool_calls={"x": 120})
    ok, fail, lock = [0], [0], threading.Lock()

    def worker(name):
        for _ in range(50):
            try:
                b.reserve_tool_call(name)
                with lock:
                    ok[0] += 1
            except BudgetExceededError:
                with lock:
                    fail[0] += 1

    ts = [threading.Thread(target=worker, args=("x" if i % 2 else "y",)) for i in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    u = b.usage()
    assert ok[0] == u.tool_calls == 300 and ok[0] + fail[0] == 800
    assert u.per_tool_calls["x"] <= 120 and sum(u.per_tool_calls.values()) == 300


# ------------------------------------------------------------------ tokens
def test_token_charging_totals_and_post_hoc_overrun_is_recorded_then_raised():
    b = budget(max_tokens=100)
    b.charge_tokens(40, 30)
    assert b.usage().total_tokens == 70 and b.remaining()[TOKENS] == 30
    err = raises_budget(TOKENS, lambda: b.charge_tokens(20, 20))
    assert err.limit == 100 and err.used == 110
    assert b.usage().total_tokens == 110, "real usage is recorded even when it blows the budget"
    assert b.remaining()[TOKENS] == 0
    raises_budget(TOKENS, b.check)


def test_prompt_and_completion_limits_are_separate_from_the_total():
    b = budget(max_prompt_tokens=50, max_completion_tokens=20, max_tokens=60)
    b.charge_tokens(30, 10)
    raises_budget(COMPLETION_TOKENS, lambda: b.charge_tokens(0, 11))
    b2 = budget(max_prompt_tokens=50, max_completion_tokens=20, max_tokens=60)
    raises_budget(PROMPT_TOKENS, lambda: b2.charge_tokens(51, 0))
    b3 = budget(max_prompt_tokens=50, max_completion_tokens=40, max_tokens=60)
    raises_budget(TOKENS, lambda: b3.charge_tokens(40, 30))


def test_ensure_can_is_a_pure_preflight_check():
    b = budget(max_tokens=100, max_prompt_tokens=80)
    b.charge_tokens(50, 20)
    b.ensure_can(prompt_tokens=10, completion_tokens=20)
    raises_budget(TOKENS, lambda: b.ensure_can(prompt_tokens=10, completion_tokens=21))
    raises_budget(PROMPT_TOKENS, lambda: b.ensure_can(prompt_tokens=31))
    assert b.usage().total_tokens == 70, "pre-flight never records usage"
    with pytest.raises(ApexError):
        b.ensure_can(prompt_tokens=-1)
    with pytest.raises(ApexError):
        b.charge_tokens(1.5, 0)
    with pytest.raises(ApexError):
        b.charge_tokens(True, 0)


def test_clamp_max_tokens_never_lets_a_call_overrun():
    b = budget(max_tokens=1000, max_completion_tokens=400)
    assert b.clamp_max_tokens(256) == 256
    assert b.clamp_max_tokens(900) == 400, "completion cap wins"
    b.charge_tokens(500, 300)
    assert b.clamp_max_tokens(900, prompt_tokens=100) == 100  # 1000 - 800 - 100 prompt, completion left 100
    b.charge_tokens(0, 100)
    raises_budget(TOKENS, lambda: b.clamp_max_tokens(10))
    b2 = budget(max_prompt_tokens=10)
    raises_budget(PROMPT_TOKENS, lambda: b2.clamp_max_tokens(5, prompt_tokens=11))


def test_charge_response_uses_the_provider_reported_usage():
    b = budget(max_tokens=100)
    b.charge_response(GenerationResponse("hi", "m", "p", prompt_tokens=12, completion_tokens=8))
    assert b.usage().prompt_tokens == 12 and b.usage().completion_tokens == 8


# ------------------------------------------------------------------ time
def test_time_budget_expires_on_the_injected_clock():
    clk = Clock()
    b = budget(clk, max_seconds=60)
    assert b.time_remaining() == 60 and b.elapsed() == 0
    b.reserve_tool_call("t")  # auto-starts the clock
    clk.advance(59.9)
    b.reserve_tool_call("t")
    assert b.time_remaining() == pytest.approx(0.1)
    clk.advance(0.1)
    err = raises_budget(TIME, lambda: b.reserve_tool_call("t"))
    assert err.limit == 60 and err.used == pytest.approx(60)
    raises_budget(TIME, b.check)
    raises_budget(TIME, lambda: b.ensure_can(completion_tokens=1))
    raises_budget(TIME, lambda: b.clamp_max_tokens(5))
    assert b.usage().tool_calls == 2


def test_pause_excludes_waiting_time_and_resume_continues():
    clk = Clock()
    b = budget(clk, max_seconds=100).start()
    clk.advance(30)
    b.pause()
    clk.advance(10_000)  # human takes a long time to approve something
    assert b.elapsed() == 30 and b.time_remaining() == 70
    b.pause()  # idempotent
    b.reserve_tool_call("t")  # still within budget while paused
    b.resume()
    clk.advance(69)
    assert b.time_remaining() == pytest.approx(1)
    clk.advance(1)
    raises_budget(TIME, b.check)


def test_unstarted_time_budget_is_not_enforced_and_deadline_timeout_caps_tools():
    clk = Clock()
    b = budget(clk, max_seconds=10)
    clk.advance(500)
    b.check()  # never started: nothing has run yet
    b.start()
    assert b.deadline_timeout(30) == 10 and b.deadline_timeout(4) == 4 and b.deadline_timeout() == 10
    clk.advance(7)
    assert b.deadline_timeout(30) == pytest.approx(3)
    clk.advance(3)
    raises_budget(TIME, lambda: b.deadline_timeout(1))
    assert b.time_remaining() == 0


# ------------------------------------------------------------------ status + callbacks
def test_status_transitions_and_one_shot_callbacks():
    warned, exhausted = [], []
    b = ResourceBudget(BudgetLimits(max_tool_calls=10, max_tokens=100, warn_fraction=0.8), clock=Clock(),
                       on_warn=lambda r, f: warned.append((r, round(f, 2))), on_exhausted=exhausted.append)
    assert b.status() == {TOOL_CALLS: OK, TOKENS: OK}
    for _ in range(7):
        b.reserve_tool_call("t")
    assert b.status()[TOOL_CALLS] == OK and warned == []
    b.reserve_tool_call("t")
    assert b.status()[TOOL_CALLS] == WARN and warned == [(TOOL_CALLS, 0.8)]
    b.reserve_tool_call("t")
    assert warned == [(TOOL_CALLS, 0.8)], "warn fires once per resource"
    b.reserve_tool_call("t")
    assert b.status()[TOOL_CALLS] == EXHAUSTED and exhausted == [TOOL_CALLS]
    raises_budget(TOOL_CALLS, lambda: b.reserve_tool_call("t"))
    assert exhausted == [TOOL_CALLS], "exhausted fires once"
    b.charge_tokens(60, 25)
    assert b.status()[TOKENS] == WARN and (TOKENS, 0.85) in warned
    assert b.warnings == [(TOOL_CALLS, 0.8), (TOKENS, 0.85)]


# ------------------------------------------------------------------ child budgets
def test_child_budget_is_capped_by_parent_remaining_and_rolls_usage_up():
    clk = Clock()
    parent = ResourceBudget(BudgetLimits(max_tokens=1000, max_tool_calls=10, max_seconds=100), clock=clk)
    parent.charge_tokens(300, 100)
    parent.reserve_tool_call("p")
    child = parent.spawn_child(max_tokens=10_000, max_tool_calls=4)
    assert child.limits.max_tokens == 600 and child.limits.max_tool_calls == 4 and child.limits.max_seconds == 100
    child.reserve_tool_call("c")
    child.charge_tokens(50, 50)
    assert parent.usage().tool_calls == 2 and parent.usage().total_tokens == 500  # 400 own + 100 from the child
    assert child.usage().tool_calls == 1 and child.usage().total_tokens == 100
    small = parent.spawn_child(max_tokens=10)
    assert small.limits.max_tokens == 10


def test_child_exhaustion_does_not_affect_siblings_but_parent_exhaustion_blocks_all_children():
    parent = ResourceBudget(BudgetLimits(max_tool_calls=5), clock=Clock())
    a, b = parent.spawn_child(max_tool_calls=2), parent.spawn_child(max_tool_calls=2)
    a.reserve_tool_call("x")
    a.reserve_tool_call("x")
    raises_budget(TOOL_CALLS, lambda: a.reserve_tool_call("x"))
    b.reserve_tool_call("x")  # sibling unaffected
    assert parent.usage().tool_calls == 3
    parent.reserve_tool_call("p")
    parent.reserve_tool_call("p")  # parent now full at 5
    err = raises_budget(TOOL_CALLS, lambda: b.reserve_tool_call("x"))  # child has room (1 left) but parent has none
    assert err.limit == 5
    assert b.usage().tool_calls == 1 and parent.usage().tool_calls == 5, "rejected call counted nowhere"


def test_child_token_overrun_also_trips_the_parent():
    parent = ResourceBudget(BudgetLimits(max_tokens=100), clock=Clock())
    child = parent.spawn_child()
    assert child.limits.max_tokens == 100
    parent.charge_tokens(60, 0)
    raises_budget(TOKENS, lambda: child.ensure_can(completion_tokens=41))
    assert child.clamp_max_tokens(500) == 40
    raises_budget(TOKENS, lambda: child.charge_tokens(0, 50))
    raises_budget(TOKENS, parent.check)


def test_concurrent_children_never_overspend_the_parent():
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads as often as possible so a check-then-increment race would show
    try:
        for _ in range(5):
            parent = ResourceBudget(BudgetLimits(max_tool_calls=100), clock=Clock())
            kids = [parent.spawn_child(max_tool_calls=100) for _ in range(8)]
            assert all(k._lock is parent._lock for k in kids), "one shared lock per budget tree is what makes this atomic"
            done = []

            def run(k):
                n = 0
                for _ in range(200):
                    try:
                        k.reserve_tool_call("w")
                        n += 1
                    except BudgetExceededError:
                        pass
                done.append(n)

            ts = [threading.Thread(target=run, args=(k,)) for k in kids]
            [t.start() for t in ts]
            [t.join() for t in ts]
            assert sum(done) == 100 == parent.usage().tool_calls == sum(k.usage().tool_calls for k in kids)
    finally:
        sys.setswitchinterval(old)


# ------------------------------------------------------------------ durable resume
def test_snapshot_restore_roundtrip_continues_where_the_run_stopped():
    clk = Clock()
    b = budget(clk, max_seconds=100, max_tokens=500, max_tool_calls=9, per_tool_calls={"shell": 2})
    b.reserve_tool_call("shell")
    b.reserve_tool_call("read")
    b.charge_tokens(120, 80)
    clk.advance(40)
    snap = b.snapshot()
    assert snap["usage"]["elapsed_seconds"] == 40 and snap["usage"]["tool_calls"] == 2 and not snap["paused"]
    clk2 = Clock(5.0)  # a new process: different monotonic origin
    r = ResourceBudget.restore(copy.deepcopy(snap), clock=clk2)
    u = r.usage()
    assert (u.prompt_tokens, u.completion_tokens, u.tool_calls, u.per_tool_calls) == (120, 80, 2, {"shell": 1, "read": 1})
    assert r.elapsed() == 40 and r.remaining()[TIME] == 60
    clk2.advance(60)
    raises_budget(TIME, r.check)
    r2 = ResourceBudget.restore(copy.deepcopy(snap), clock=Clock())
    r2.reserve_tool_call("shell")
    raises_budget("tool_calls:shell", lambda: r2.reserve_tool_call("shell"))
    # a paused run restores paused: time does not advance until resume
    b.pause()
    c3 = Clock(0)
    r3 = ResourceBudget.restore(b.snapshot(), clock=c3)
    c3.advance(1e6)
    assert r3.elapsed() == 40
    r3.resume()
    c3.advance(10)
    assert r3.elapsed() == 50


def test_restore_rejects_corrupt_snapshots():
    snap = budget(max_tokens=10).snapshot()
    for mutate in (lambda s: s.update(version=99), lambda s: s["usage"].update(prompt_tokens=-1),
                   lambda s: s["usage"].update(elapsed_seconds=-1), lambda s: s["usage"].update(tool_calls=0, per_tool_calls={"x": 3}),
                   lambda s: s["limits"].update(max_tokens=-5), lambda s: s.pop("usage"), lambda s: s["usage"].pop("tool_calls")):
        bad = copy.deepcopy(snap)
        mutate(bad)
        with pytest.raises(ApexError) as ei:
            ResourceBudget.restore(bad)
        assert ei.value.code in ("INVALID_BUDGET_SNAPSHOT", "INVALID_BUDGET")
    with pytest.raises(ApexError):
        ResourceBudget.restore("nope")  # type: ignore[arg-type]


# ------------------------------------------------------------------ in a real agent-style loop
def test_budget_stops_an_agent_loop_cleanly_with_partial_progress():
    clk = Clock()
    b = ResourceBudget(BudgetLimits(max_tool_calls=4, max_tokens=10_000), clock=clk)
    done = []
    with pytest.raises(BudgetExceededError) as ei:
        for step in range(100):
            b.ensure_can(prompt_tokens=100, completion_tokens=b.clamp_max_tokens(256, prompt_tokens=100))
            with b.tool_call(f"tool{step % 2}"):
                done.append(step)
            b.charge_tokens(100, 50)
            clk.advance(1)
    assert ei.value.resource == TOOL_CALLS and done == [0, 1, 2, 3]
    u = b.usage()
    assert u.tool_calls == 4 and u.total_tokens == 600 and u.elapsed_seconds == 4
    assert u.to_dict()["total_tokens"] == 600


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("PASS: time/token/tool-call budgets enforced atomically, thread-safe, with child budgets and durable resume")
        print("APEX-098 PASS: resource budgeting")
    raise SystemExit(rc)
