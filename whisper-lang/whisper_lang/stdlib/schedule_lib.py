"""WHISP-566: std.schedule - ``every <duration>:`` recurring job scheduler.

Register jobs with ``every`` and drive them with ``run_due`` (or the
blocking ``run_forever`` loop):

>>> clock = ManualClock()
... sched = Scheduler(clock=clock)
... sched.every("30s", lambda: print("tick"))
... clock.advance(31); sched.run_due()       # ['job1'] - the callable ran

Durations accept numbers (seconds), ``datetime.timedelta``, and
strings like ``"30s"``, ``"5m"``, ``"2h"``, ``"1d"`` or compounds such
as ``"1h30m"``.  Missed occurrences are skipped (counted on the job),
job exceptions are captured on the job instead of killing the
scheduler, and jobs can be paused/resumed/cancelled.  ``ManualClock``
makes scheduling fully deterministic in tests; the default clock is
``time.monotonic``.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Callable, Iterable, Optional, Union

__all__ = ["Scheduler", "Job", "ManualClock", "parse_duration", "every"]

_UNIT_SECONDS = {
    "s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0, "seconds": 1.0,
    "m": 60.0, "min": 60.0, "mins": 60.0, "minute": 60.0, "minutes": 60.0,
    "h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "hour": 3600.0, "hours": 3600.0,
    "d": 86400.0, "day": 86400.0, "days": 86400.0,
    "w": 604800.0, "week": 604800.0, "weeks": 604800.0,
}
_DURATION_RE = re.compile(
    r"^\s*(?:every\s+)?((?:\d+(?:\.\d+)?\s*[A-Za-z]+)+)\s*$")
_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([A-Za-z]+)")


def parse_duration(spec) -> float:
    """Parse a duration spec into seconds (float). Raises ValueError."""
    if isinstance(spec, timedelta):
        seconds = spec.total_seconds()
    elif isinstance(spec, (int, float)) and not isinstance(spec, bool):
        seconds = float(spec)
    elif isinstance(spec, str):
        m = _DURATION_RE.match(spec.strip())
        if not m:
            raise ValueError(
                f"cannot parse duration {spec!r}; try '30s', '5m', '1h30m', or seconds")
        seconds = 0.0
        for amount, unit in _PART_RE.findall(m.group(1)):
            key = unit.lower()
            if key not in _UNIT_SECONDS:
                raise ValueError(f"unknown duration unit {unit!r} in {spec!r}")
            seconds += float(amount) * _UNIT_SECONDS[key]
    else:
        raise ValueError(f"unsupported duration type {type(spec).__name__}: {spec!r}")
    if seconds <= 0:
        raise ValueError(f"duration must be positive, got {seconds}")
    return seconds


class ManualClock:
    """Deterministic clock for tests: now() returns the manual time."""

    def __init__(self, start: float = 0.0):
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("ManualClock cannot go backwards")
        self._now += float(seconds)
        return self._now


@dataclass
class Job:
    name: str
    interval: float
    fn: Callable
    next_due: float
    runs: int = 0
    failures: int = 0
    skipped: int = 0
    last_error: Optional[str] = None
    last_run_at: Optional[float] = None
    enabled: bool = True

    def __repr__(self):
        return (f"Job({self.name!r} every={self.interval}s runs={self.runs}"
                f" failures={self.failures})")


class Scheduler:
    """Interval scheduler over an injectable clock."""

    def __init__(self, clock=None):
        # clock: object with now(), a callable returning float, or None (monotonic)
        if clock is None:
            self._now_fn = time.monotonic
        elif hasattr(clock, "now"):
            self._now_fn = clock.now
        elif callable(clock):
            self._now_fn = clock
        else:
            raise TypeError("clock must be a callable, an object with now(), or None")
        self._jobs: list = []
        self._counter = 0
        self._lock = threading.Lock()

    def _now(self) -> float:
        return float(self._now_fn())

    # -- registration --
    def every(self, duration, fn: Callable, name: Optional[str] = None,
              start_in=None) -> Job:
        """Schedule `fn` every `duration`; first run after `start_in`
        seconds (default: one full interval from now)."""
        if not callable(fn):
            raise TypeError(f"job body must be callable, got {type(fn).__name__}")
        interval = parse_duration(duration)
        delay = interval if start_in is None else float(start_in)
        if delay < 0:
            raise ValueError(f"start_in must be >= 0, got {start_in}")
        with self._lock:
            self._counter += 1
            job = Job(name=name or f"job{self._counter}", interval=interval,
                      fn=fn, next_due=self._now() + delay)
            self._jobs.append(job)
            return job

    # -- queries --
    def jobs(self) -> list:
        with self._lock:
            return list(self._jobs)

    def job(self, name: str) -> Optional[Job]:
        with self._lock:
            for j in self._jobs:
                if j.name == name:
                    return j
        return None

    def next_due_in(self, name: str) -> Optional[float]:
        job = self.job(name)
        if job is None:
            return None
        return max(0.0, job.next_due - self._now())

    # -- control --
    def cancel(self, target) -> bool:
        """Remove a job by Job instance or name."""
        with self._lock:
            for j in list(self._jobs):
                if j is target or j.name == target:
                    self._jobs.remove(j)
                    return True
        return False

    def pause(self, name: str) -> bool:
        job = self.job(name)
        if job is None:
            return False
        job.enabled = False
        return True

    def resume(self, name: str) -> bool:
        """Re-enable; next run is one interval from now (no burst catch-up)."""
        job = self.job(name)
        if job is None:
            return False
        job.enabled = True
        job.next_due = self._now() + job.interval
        return True

    # -- execution --
    def run_due(self, now: Optional[float] = None) -> list:
        """Run every enabled due job once. Returns names of jobs that ran
        (including ones that raised - see Job.last_error/failures)."""
        now = self._now() if now is None else float(now)
        ran: list = []
        with self._lock:
            due = [j for j in self._jobs if j.enabled and j.next_due <= now]
        for job in due:
            ran.append(job.name)
            job.last_run_at = now
            try:
                job.fn()
                job.runs += 1
            except Exception as exc:  # captured, scheduler keeps going
                job.failures += 1
                job.last_error = f"{type(exc).__name__}: {exc}"
            # reschedule: skip missed occurrences, land in the future
            missed = int((now - job.next_due) // job.interval)
            job.skipped += missed
            job.next_due += job.interval * (missed + 1)
        return ran

    def run_forever(self, duration: float = 60.0, poll: float = 0.05) -> int:
        """Blocking loop (real-time clocks) for `duration` seconds.
        Returns total executions. Prefer run_due with a ManualClock in tests."""
        started = self._now()
        executions = 0
        while self._now() - started < duration:
            executions += len(self.run_due())
            time.sleep(poll)
        executions += len(self.run_due())
        return executions


def every(duration, fn, scheduler: Optional[Scheduler] = None, **kw) -> Job:
    """Convenience: register on `scheduler` (or a fresh one-off check
    that the duration parses). Module-level ``every`` mirrors the
    Whisper ``every <duration>:`` syntax for hosts that wire their
    own scheduler loop."""
    if scheduler is None:
        parse_duration(duration)  # validate early
        raise TypeError("every() needs a Scheduler; use Scheduler().every(...)")
    return scheduler.every(duration, fn, **kw)
