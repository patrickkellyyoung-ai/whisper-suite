"""WHISP-566 acceptance: std.schedule recurring job scheduler.

Run: python tests/v04/test_whisp_566_schedule.py
"""
from __future__ import annotations

import sys
import time
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.schedule_lib import (  # noqa: E402
    ManualClock, Scheduler, every, parse_duration,
)


def test_parse_duration_forms():
    assert parse_duration(30) == 30.0
    assert parse_duration(2.5) == 2.5
    assert parse_duration(timedelta(minutes=2)) == 120.0
    assert parse_duration("30s") == 30.0
    assert parse_duration("5m") == 300.0
    assert parse_duration("2h") == 7200.0
    assert parse_duration("1d") == 86400.0
    assert parse_duration("1w") == 604800.0
    assert parse_duration("1h30m") == 5400.0
    assert parse_duration("every 45 seconds") == 45.0
    assert parse_duration("1.5h") == 5400.0


def test_parse_duration_errors():
    for bad in ("", "abc", "5x", "0s", "-3m", 0, -1, None, "5", "m5"):
        try:
            parse_duration(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_basic_scheduling_and_reschedule():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    calls = []
    job = sched.every("30s", lambda: calls.append(clock.now()))
    assert job.name == "job1" and job.interval == 30.0
    assert sched.run_due() == []                 # not due yet (t=0)
    clock.advance(29)
    assert sched.run_due() == []
    clock.advance(1)                             # t=30: due
    assert sched.run_due() == ["job1"]
    assert calls == [30.0] and job.runs == 1
    assert sched.run_due() == []                 # next due at 60
    clock.advance(30)
    assert sched.run_due() == ["job1"] and job.runs == 2


def test_start_in_zero_runs_immediately():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    calls = []
    sched.every(10, lambda: calls.append(1), start_in=0)
    assert sched.run_due() == ["job1"] and calls == [1]


def test_missed_occurrences_skipped_not_burst():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    job = sched.every(10, lambda: None)
    clock.advance(105)                           # ~10 intervals missed
    ran = sched.run_due()
    assert ran == ["job1"] and job.runs == 1     # ran once, not 10 times
    assert job.skipped >= 9, job.skipped
    assert sched.next_due_in("job1") > 0


def test_exception_captured_scheduler_continues():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    good = []
    def boom():
        raise RuntimeError("kaboom")
    bad_job = sched.every(10, boom, name="bad")
    sched.every(10, lambda: good.append(1), name="good")
    clock.advance(10)
    ran = sched.run_due()
    assert ran == ["bad", "good"]
    assert bad_job.failures == 1 and "kaboom" in bad_job.last_error
    assert bad_job.runs == 0 and good == [1]
    clock.advance(10)                            # bad job participates again next cycle
    sched.run_due()
    assert bad_job.failures == 2


def test_pause_resume_cancel():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    calls = []
    job = sched.every(10, lambda: calls.append(1), name="pinger")
    assert sched.pause("pinger") is True
    clock.advance(50)
    assert sched.run_due() == [] and calls == []
    assert sched.resume("pinger") is True
    assert sched.next_due_in("pinger") == 10.0   # rescheduled from resume point
    clock.advance(9)
    assert sched.run_due() == []
    clock.advance(1)
    assert sched.run_due() == ["pinger"] and calls == [1]
    assert sched.cancel("pinger") is True
    assert sched.cancel("pinger") is False
    assert sched.job("pinger") is None
    assert sched.pause("ghost") is False and sched.resume("ghost") is False
    assert sched.next_due_in("ghost") is None


def test_multiple_jobs_independent_intervals():
    clock = ManualClock()
    sched = Scheduler(clock=clock)
    sched.every("10s", lambda: None, name="fast")
    sched.every("30s", lambda: None, name="slow")
    clock.advance(30)
    assert sched.run_due() == ["fast", "slow"]  # both due at t=30


def test_module_level_every_helper():
    sched = Scheduler(clock=ManualClock())
    job = every("1m", lambda: None, scheduler=sched)
    assert job.interval == 60.0 and sched.job(job.name) is job
    try:
        every("1m", lambda: None)
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError without a scheduler")


def test_real_clock_run_forever_smoke():
    sched = Scheduler()  # monotonic real clock
    calls = []
    sched.every(0.02, lambda: calls.append(time.monotonic()))
    n = sched.run_forever(duration=0.25, poll=0.01)
    assert n >= 3 and len(calls) >= 3, (n, len(calls))


def test_manual_clock_backwards_rejected():
    clock = ManualClock(10)
    try:
        clock.advance(-1)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-566 PASS: std.schedule ({len(tests)} tests) - every() recurring jobs")
    print("WHISP566_SCHEDULE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
