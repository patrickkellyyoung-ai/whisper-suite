"""Tests for request cancellation in the decode loop (ATLAS3-106)."""

import os
import sys
import threading

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import decode_cancel as dc  # noqa: E402


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def always_token(tok):
    """Step function that always makes the same token the most likely."""
    def step(ids):
        logits = [0.0] * 6
        logits[tok] = 9.0
        return logits
    return step


# ---- token basics -----------------------------------------------------------------------

def test_new_token_is_not_cancelled():
    assert dc.CancelToken().is_cancelled() is False
    assert dc.CancelToken().reason is None


def test_cancel_sets_reason():
    t = dc.CancelToken()
    assert t.cancel("user") is True
    assert t.is_cancelled() and t.reason == "user"


def test_first_cancel_reason_wins():
    t = dc.CancelToken()
    t.cancel("first")
    assert t.cancel("second") is False
    assert t.reason == "first"


def test_cancel_requires_reason():
    with pytest.raises(ValueError):
        dc.CancelToken().cancel("")


def test_raise_if_cancelled_raises_with_reason():
    t = dc.CancelToken()
    t.raise_if_cancelled()
    t.cancel("client-gone")
    with pytest.raises(dc.CancelledError, match="client-gone"):
        t.raise_if_cancelled()


def test_deadline_cancels_on_injected_clock():
    clock = FakeClock(10.0)
    t = dc.CancelToken(deadline=15.0, clock=clock)
    assert not t.is_cancelled()
    clock.t = 15.0
    assert t.is_cancelled()
    assert t.reason == "deadline"


def test_deadline_does_not_override_explicit_reason():
    clock = FakeClock(0.0)
    t = dc.CancelToken(deadline=5.0, clock=clock)
    t.cancel("user")
    clock.t = 99.0
    assert t.reason == "user"


# ---- decode loop ---------------------------------------------------------------------------

def test_uncancelled_loop_runs_to_length():
    res = dc.decode_loop(always_token(2), dc.greedy, dc.CancelToken(), 5, eos_id=None)
    assert res.finish == dc.FINISH_LENGTH
    assert res.ids == [2] * 5


def test_eos_stops_the_loop_without_emitting_it():
    res = dc.decode_loop(always_token(3), dc.greedy, dc.CancelToken(), 9, eos_id=3)
    assert res.finish == dc.FINISH_EOS
    assert res.ids == []


def test_cancel_before_first_step_generates_nothing():
    t = dc.CancelToken()
    t.cancel("early")
    calls = {"n": 0}

    def step(ids):
        calls["n"] += 1
        return [0.0, 1.0]

    res = dc.decode_loop(step, dc.greedy, t, 10, eos_id=None)
    assert res.finish == dc.FINISH_CANCELLED and res.reason == "early"
    assert res.ids == [] and calls["n"] == 0


def test_cancel_during_step_stops_before_next_step():
    t = dc.CancelToken()
    res = dc.decode_loop(dc.cancel_after(t, 3, "user"), dc.greedy, t, 50, eos_id=None)
    assert res.finish == dc.FINISH_CANCELLED
    assert res.reason == "user"
    assert len(res.ids) == 3


def test_partial_output_is_kept_on_cancel():
    t = dc.CancelToken()
    res = dc.decode_loop(dc.cancel_after(t, 2), dc.greedy, t, 20, eos_id=None)
    assert res.ids == [1, 1]


def test_no_step_runs_after_cancel_is_observed():
    t = dc.CancelToken()
    counts = {"n": 0}

    def step(ids):
        counts["n"] += 1
        if counts["n"] == 2:
            t.cancel("stop")
        return [0.0, 1.0]

    dc.decode_loop(step, dc.greedy, t, 10, eos_id=None)
    assert counts["n"] == 2


def test_deadline_stops_decoding_mid_loop():
    clock = FakeClock(0.0)
    t = dc.CancelToken(deadline=3.0, clock=clock)
    steps = {"n": 0}

    def step(ids):
        steps["n"] += 1
        clock.t += 1.0
        return [0.0, 1.0]

    res = dc.decode_loop(step, dc.greedy, t, 100, eos_id=None)
    assert res.finish == dc.FINISH_CANCELLED and res.reason == "deadline"
    assert len(res.ids) == 3


def test_cancel_from_another_thread_stops_the_loop():
    t = dc.CancelToken()
    started = threading.Event()
    release = threading.Event()
    steps = {"n": 0}

    def step(ids):
        steps["n"] += 1
        if steps["n"] == 1:
            started.set()
            release.wait(timeout=5)
        return [0.0, 1.0]

    out = {}

    def run():
        out["res"] = dc.decode_loop(step, dc.greedy, t, 1000, eos_id=None)

    worker = threading.Thread(target=run)
    worker.start()
    assert started.wait(timeout=5)
    t.cancel("http-disconnect")
    release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    res = out["res"]
    assert res.finish == dc.FINISH_CANCELLED
    assert res.reason == "http-disconnect"
    assert len(res.ids) == 1


def test_cancelling_after_finish_changes_nothing():
    t = dc.CancelToken()
    res = dc.decode_loop(always_token(1), dc.greedy, t, 3, eos_id=None)
    t.cancel("late")
    assert res.finish == dc.FINISH_LENGTH and len(res.ids) == 3


def test_zero_budget_returns_length_immediately():
    res = dc.decode_loop(always_token(1), dc.greedy, dc.CancelToken(), 0, eos_id=None)
    assert res.finish == dc.FINISH_LENGTH and res.ids == []


def test_negative_budget_rejected():
    with pytest.raises(ValueError):
        dc.decode_loop(always_token(1), dc.greedy, dc.CancelToken(), -1, eos_id=None)


def test_loop_without_token_still_works():
    res = dc.decode_loop(always_token(4), dc.greedy, None, 2, eos_id=None)
    assert res.ids == [4, 4] and res.finish == dc.FINISH_LENGTH


def test_cancel_on_final_step_reports_cancelled():
    t = dc.CancelToken()
    res = dc.decode_loop(dc.cancel_after(t, 4), dc.greedy, t, 4, eos_id=None)
    assert res.finish == dc.FINISH_CANCELLED
    assert len(res.ids) == 4


def test_greedy_picks_max_logit():
    assert dc.greedy([0.1, 9.0, 3.0]) == 1


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-106-R2 PASS")
    raise SystemExit(code)
