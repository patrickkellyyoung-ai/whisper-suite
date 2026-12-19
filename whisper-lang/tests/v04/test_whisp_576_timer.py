"""Actual monotonic waits, background callbacks and native Whisper execution."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.stdlib.time_lib import Duration
from whisper_lang.stdlib.timer_lib import Countdown, countdown, debounce, throttle
from whisper_lang.vm.full_runtime import run_whisper_program


def test_real_countdown_and_cancellation():
    timer = Countdown(Duration.millis(20))
    assert not timer.expired
    started = time.monotonic()
    assert timer.wait()
    assert timer.expired and timer.remaining.is_zero()
    assert time.monotonic() - started >= 0.01
    cancel = threading.Event()
    cancel.set()
    assert not countdown(10, cancel)
    assert countdown(0)


def test_real_debounce_last_arguments_and_cleanup():
    calls = []
    with debounce(0.03, lambda value, *, suffix: calls.append(value + suffix)) as job:
        job("first", suffix="!")
        job("last", suffix="?")
        assert not job.wait(0)
        assert job.wait(2)
        assert calls == ["last?"]
    assert not job._worker.is_alive()
    with pytest.raises(RuntimeError, match="closed"):
        job("late", suffix="!")


def test_cancel_pending_and_wait_running_callback():
    calls = []
    with debounce(1, calls.append) as job:
        job("discard")
        assert job.cancel()
        assert job.wait(0)
        assert calls == []
    entered, release = threading.Event(), threading.Event()
    def blocking():
        entered.set()
        assert release.wait(2)
        calls.append("completed")
    job = debounce(0, blocking)
    try:
        job()
        assert entered.wait(2)
        assert not job.cancel()
        assert not job.wait(0)
        release.set()
        assert job.wait(2)
        assert calls == ["completed"]
    finally:
        release.set()
        job.close()


@pytest.mark.parametrize("error", [ValueError, SystemExit])
def test_background_failures_are_logged_and_raised(caplog, error):
    def fail():
        raise error("actual callback failure")
    job = debounce(0, fail)
    job()
    with pytest.raises(error, match="actual callback failure"):
        job.wait(2)
    with pytest.raises(error, match="actual callback failure"):
        job.close()
    assert not job._worker.is_alive()
    assert "Debounced callback failed" in caplog.text


def test_real_leading_throttle_and_concurrent_gate():
    calls = []
    fn = throttle(0.03, lambda value: calls.append(value) or value * 2)
    first = fn(3)
    assert first.executed and first.value == 6
    assert not fn(4).executed
    time.sleep(0.04)
    assert fn(5).value == 10
    assert calls == [3, 5]
    gate = throttle(10, calls.append)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(gate, range(16)))
    assert sum(result.executed for result in results) == 1
    assert len(calls) == 3


@pytest.mark.parametrize("duration,error", [
    (-1, ValueError), (float("nan"), ValueError), (float("inf"), ValueError),
    (True, TypeError), ("1s", TypeError), (10**500, ValueError),
])
def test_invalid_durations_never_start_workers(duration, error):
    with pytest.raises(error):
        debounce(duration, print)
    with pytest.raises(error):
        throttle(duration, print)
    with pytest.raises(error):
        countdown(duration)


def test_actual_whisper_debounced_callback():
    source = (
        "import std.timer as timer\n"
        "fn save(value):\n"
        "    print(value)\n"
        "fn main():\n"
        "    let job = timer.debounce(0.03, save)\n"
        '    job("first")\n'
        '    job("last")\n'
        "    let finished = job.wait(2)\n"
        "    job.close()\n"
        "    return finished\n"
    )
    result, output, _ = run_whisper_program(source, capture_stdout=True)
    assert result is True
    assert output == ["last"]
