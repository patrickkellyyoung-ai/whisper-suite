"""Tests for APEX2-067-R2: zero-restart ATLAS hot-swap controller."""

import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.atlas_v3.hotswap_ctrl import (  # noqa: E402
    PHASE_ROLLED_BACK,
    PHASE_SWAPPED,
    HotSwapController,
    HotSwapError,
)


class Model:
    def __init__(self, name):
        self.name = name

    def generate(self, text):
        return f"{self.name}:{text}"


def steps_loader(name, steps=4, fail_at=None):
    """Loader that reports `steps` progress points, optionally failing partway."""

    def loader(report):
        for i in range(1, steps + 1):
            if fail_at is not None and i == fail_at:
                raise OSError("disk read failed")
            report(i / steps, "loading")
        return Model(name)

    return loader


def test_first_swap_installs_model_and_reports_full_progress():
    ctrl = HotSwapController()
    seen = []
    rec = ctrl.swap("atlas-a", steps_loader("A"), progress=lambda f, p: seen.append(f))
    assert rec.outcome == PHASE_SWAPPED
    assert ctrl.active_label == "atlas-a"
    assert seen[0] == 0.0 and seen[-1] == 1.0
    assert seen == sorted(seen)


def test_requests_see_new_model_after_swap():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    ctrl.swap("atlas-new", steps_loader("new"))
    with ctrl.acquire() as m:
        assert m.generate("hi") == "new:hi"


def test_request_started_before_swap_finishes_on_old_model():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    started, finish = threading.Event(), threading.Event()
    result = {}

    def long_request():
        with ctrl.acquire() as m:
            started.set()
            finish.wait(timeout=10)
            result["out"] = m.generate("x")

    t = threading.Thread(target=long_request)
    t.start()
    started.wait(timeout=10)
    ctrl.swap("atlas-new", steps_loader("new"))
    assert ctrl.active_label == "atlas-new"
    # The old model is retired but still referenced by the in-flight request.
    assert "atlas-old" not in ctrl.released_labels
    finish.set()
    t.join(timeout=10)
    assert result["out"] == "old:x"
    assert "atlas-old" in ctrl.released_labels


def test_old_model_is_released_immediately_when_idle():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    ctrl.swap("atlas-new", steps_loader("new"))
    assert ctrl.released_labels == ["atlas-old"]


def test_failed_load_rolls_back_and_keeps_old_model_active():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    rec = ctrl.swap("atlas-bad", steps_loader("bad", steps=4, fail_at=3))
    assert rec.outcome == PHASE_ROLLED_BACK
    assert "disk read failed" in rec.error
    assert ctrl.active_label == "atlas-old"
    assert ctrl.phase == PHASE_ROLLED_BACK
    with ctrl.acquire() as m:
        assert m.generate("still") == "old:still"


def test_failed_load_keeps_progress_monotonic_up_to_failure():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    rec = ctrl.swap("atlas-bad", steps_loader("bad", steps=4, fail_at=3))
    assert rec.progress_trail == [0.0, 0.25, 0.5]


def test_loader_returning_none_is_rejected_and_rolled_back():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    rec = ctrl.swap("atlas-none", lambda report: None)
    assert rec.outcome == PHASE_ROLLED_BACK
    assert "empty_model" in rec.error
    assert ctrl.active_label == "atlas-old"


def test_progress_out_of_range_is_rejected():
    ctrl = HotSwapController(Model("old"), "atlas-old")

    def bad(report):
        report(1.5, "oops")
        return Model("never")

    rec = ctrl.swap("atlas-oob", bad)
    assert rec.outcome == PHASE_ROLLED_BACK
    assert "bad_progress" in rec.error
    assert ctrl.active_label == "atlas-old"


def test_progress_never_decreases_even_if_loader_reports_backwards():
    ctrl = HotSwapController()

    def loader(report):
        report(0.6, "a")
        report(0.2, "b")
        report(1.0, "c")
        return Model("m")

    rec = ctrl.swap("m", loader)
    # Loader's own 1.0, then the controller's final "ready" 1.0.
    assert rec.progress_trail == [0.0, 0.6, 0.6, 1.0, 1.0]


def test_second_swap_while_one_is_loading_is_refused():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    gate = threading.Event()
    entered = threading.Event()

    def slow(report):
        entered.set()
        gate.wait(timeout=10)
        return Model("slow")

    t = threading.Thread(target=lambda: ctrl.swap("slow", slow))
    t.start()
    entered.wait(timeout=10)
    with pytest.raises(HotSwapError) as e:
        ctrl.swap("second", steps_loader("second"))
    assert e.value.code == "swap_busy"
    gate.set()
    t.join(timeout=10)
    assert ctrl.active_label == "slow"


def test_acquire_with_no_model_is_an_error():
    ctrl = HotSwapController()
    with pytest.raises(HotSwapError) as e:
        with ctrl.acquire():
            pass
    assert e.value.code == "no_active_model"


def test_history_records_each_attempt_in_order():
    ctrl = HotSwapController(Model("old"), "atlas-old")
    ctrl.swap("one", steps_loader("one"))
    ctrl.swap("two", steps_loader("two", fail_at=2))
    outcomes = [(r.label, r.outcome) for r in ctrl.history]
    assert outcomes == [("one", PHASE_SWAPPED), ("two", PHASE_ROLLED_BACK)]


def test_many_sequential_swaps_release_every_old_model():
    ctrl = HotSwapController(Model("m0"), "m0")
    for i in range(1, 6):
        ctrl.swap(f"m{i}", steps_loader(f"m{i}"))
    assert ctrl.active_label == "m5"
    assert ctrl.released_labels == ["m0", "m1", "m2", "m3", "m4"]


def test_progress_callback_exception_rolls_back_without_losing_active():
    ctrl = HotSwapController(Model("old"), "atlas-old")

    def boom(fraction, phase):
        if fraction > 0.4:
            raise RuntimeError("UI gone")

    rec = ctrl.swap("atlas-ui", steps_loader("new", steps=4), progress=boom)
    assert rec.outcome == PHASE_ROLLED_BACK
    assert ctrl.active_label == "atlas-old"
