"""Tests for the GPU memory watchdog and OOM recovery (ATLAS3-078)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import oom_watchdog as ow  # noqa: E402

GB = 1024 ** 3


class FakeMem:
    """Mutable reader: set .free to simulate memory changing over time."""

    def __init__(self, free, total=10 * GB):
        self.free = free
        self.total = total

    def __call__(self):
        return self.free, self.total


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(free_frac, shedders=(), cooldown=5.0):
    mem = FakeMem(int(10 * GB * free_frac))
    clock = FakeClock()
    wd = ow.MemoryWatchdog(reader=mem, warn_below=0.15, critical_below=0.05,
                           cooldown_s=cooldown, clock=clock)
    for s in shedders:
        wd.add_shedder(s)
    return wd, mem, clock


def releaser(mem, amount_gb):
    def shed():
        mem.free += int(amount_gb * GB)
        return int(amount_gb * GB)
    shed.__name__ = "release"
    return shed


# ---- classification ----------------------------------------------------------------

def test_ok_level_above_warn_threshold():
    wd, _, _ = make(0.5)
    assert wd.level() == ow.OK


def test_warn_level_between_thresholds():
    wd, _, _ = make(0.10)
    assert wd.level() == ow.WARN


def test_critical_level_below_critical_threshold():
    wd, _, _ = make(0.02)
    assert wd.level() == ow.CRITICAL


def test_threshold_boundaries():
    wd, _, _ = make(0.5)
    assert wd.level(0.15) == ow.OK
    assert wd.level(0.1499) == ow.WARN
    assert wd.level(0.05) == ow.WARN
    assert wd.level(0.0499) == ow.CRITICAL


def test_fraction_free_matches_reading():
    wd, _, _ = make(0.3)
    assert wd.fraction_free() == pytest.approx(0.3, rel=1e-6)


def test_invalid_thresholds_rejected():
    with pytest.raises(ow.WatchdogError):
        ow.MemoryWatchdog(reader=FakeMem(1), warn_below=0.05, critical_below=0.15)


def test_negative_cooldown_rejected():
    with pytest.raises(ow.WatchdogError):
        ow.MemoryWatchdog(reader=FakeMem(1), cooldown_s=-1)


def test_zero_total_reading_rejected():
    wd = ow.MemoryWatchdog(reader=FakeMem(0, total=0))
    with pytest.raises(ow.WatchdogError, match="total"):
        wd.fraction_free()


def test_free_above_total_rejected():
    wd = ow.MemoryWatchdog(reader=FakeMem(11 * GB, total=10 * GB))
    with pytest.raises(ow.WatchdogError, match="outside"):
        wd.fraction_free()


# ---- shedding ----------------------------------------------------------------------

def test_ok_poll_does_not_shed():
    calls = []
    wd, _, _ = make(0.5, shedders=[lambda: calls.append(1) or 0])
    out = wd.poll()
    assert out["level"] == ow.OK
    assert calls == []


def test_critical_poll_runs_shedders_until_recovered():
    wd, mem, _ = make(0.02)
    wd.add_shedder(releaser(mem, 1.0))   # 0.02 -> 0.12, above critical
    wd.add_shedder(releaser(mem, 5.0))   # must not run
    out = wd.poll()
    assert out["level"] == ow.CRITICAL
    assert out["freed_bytes"] == 1 * GB
    assert [e["shedder"] for e in wd.shed_log] == ["release"]


def test_shedders_all_run_when_insufficient():
    wd, mem, _ = make(0.01)
    wd.add_shedder(releaser(mem, 0.1))
    wd.add_shedder(releaser(mem, 0.1))
    wd.poll()
    assert len(wd.shed_log) == 2


def test_cooldown_blocks_repeated_shedding():
    wd, mem, clock = make(0.01, cooldown=10.0)
    wd.add_shedder(releaser(mem, 0.1))
    wd.poll()
    mem.free = int(0.01 * 10 * GB)        # back to critical
    clock.t = 3.0
    out = wd.poll()
    assert out["cooling"] is True
    assert out["freed_bytes"] == 0
    assert len(wd.shed_log) == 1


def test_shedding_resumes_after_cooldown():
    wd, mem, clock = make(0.01, cooldown=10.0)
    wd.add_shedder(releaser(mem, 0.1))
    wd.poll()
    mem.free = int(0.01 * 10 * GB)
    clock.t = 11.0
    out = wd.poll()
    assert out["cooling"] is False
    assert len(wd.shed_log) == 2


def test_warn_level_does_not_shed():
    wd, _, _ = make(0.10)
    wd.add_shedder(lambda: 1 / 0)         # would blow up if called
    assert wd.poll()["level"] == ow.WARN


# ---- recovery wrapper ------------------------------------------------------------

def test_success_returns_value_without_shedding():
    wd, _, _ = make(0.5)
    assert ow.run_with_recovery(lambda: 42, wd) == 42
    assert wd.shed_log == []


def test_non_oom_error_propagates_unchanged():
    wd, _, _ = make(0.5)

    def boom():
        raise ValueError("shape is wrong")

    with pytest.raises(ValueError, match="shape"):
        ow.run_with_recovery(boom, wd)


def test_oom_then_success_after_shedding():
    wd, mem, _ = make(0.5)
    wd.add_shedder(releaser(mem, 0.5))
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("CUDA error: out of memory")
        return "ok"

    assert ow.run_with_recovery(flaky, wd, max_retries=2) == "ok"
    assert attempts["n"] == 2
    assert len(wd.shed_log) == 1


def test_oom_exhausts_retries_and_raises_watchdog_error():
    wd, _, _ = make(0.5)

    def always_oom():
        raise RuntimeError("out of memory")

    with pytest.raises(ow.WatchdogError, match="2 retries"):
        ow.run_with_recovery(always_oom, wd, max_retries=2)


def test_oom_retry_count_is_bounded():
    wd, _, _ = make(0.5)
    calls = {"n": 0}

    def always_oom():
        calls["n"] += 1
        raise RuntimeError("out of memory")

    with pytest.raises(ow.WatchdogError):
        ow.run_with_recovery(always_oom, wd, max_retries=3)
    assert calls["n"] == 4                # first try + 3 retries


def test_negative_max_retries_rejected():
    wd, _, _ = make(0.5)
    with pytest.raises(ow.WatchdogError):
        ow.run_with_recovery(lambda: 1, wd, max_retries=-1)


def test_is_oom_recognises_messages_and_type_names():
    assert ow.is_oom(RuntimeError("CUDA error: out of memory"))
    assert ow.is_oom(RuntimeError("Out of memory while allocating"))
    assert not ow.is_oom(RuntimeError("index out of range"))

    class OutOfMemoryError(Exception):
        pass

    assert ow.is_oom(OutOfMemoryError("x"))


# ---- real GPU reader -------------------------------------------------------------------

def test_real_cuda_reader_reports_sane_memory():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    free, total = ow.torch_reader(0)()
    assert total > 0
    assert 0 <= free <= total


def test_real_cuda_watchdog_classifies_live_device():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    wd = ow.MemoryWatchdog(reader=ow.torch_reader(0))
    assert wd.level() in (ow.OK, ow.WARN, ow.CRITICAL)
    out = wd.poll()
    assert 0.0 <= out["fraction_free"] <= 1.0


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-078-R2 PASS")
    raise SystemExit(code)
