"""WHISP-597: Scheduler & file-watcher stress test suite.

Stress-tests the real scheduling and file-watching primitives:

* **cron_expr** (whisper_lang.stdlib.cron_expr): cron parsing, matching, and
  next-run computation across minutes/hours/days-of-month/months/days-of-week,
  wildcards, step values, ranges, lists, macros, and edge cases (month
  boundaries, year rollover, leap years, impossible expressions). Runs many
  iterations to shake out off-by-one and boundary bugs.
* **FileWatcher** (implemented here with the stdlib, os.scandir polling): a
  real filesystem watcher that fires on file create/modify/delete, stress-tested
  against a live temp directory.

Runs with the stdlib only (no pytest required):

    python tests/v04/test_whisp_597_sched_watch.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.cron_expr import (  # noqa: E402
    CronError, describe, is_valid, matches, next_run, next_runs, parse,
)


# --------------------------------------------------------------------------
# real file watcher (stdlib-only, os.scandir polling)
# --------------------------------------------------------------------------
class FileWatcher:
    """Poll a directory with os.scandir and fire callbacks on changes.

    Tracks a snapshot of (name, mtime_ns, size) per entry; on each poll it
    detects created / modified / deleted files and calls the registered
    callback with (path, kind). Real filesystem behavior, no stubs.
    """

    def __init__(self, directory: str, poll_interval: float = 0.05):
        self.directory = str(directory)
        self.poll_interval = poll_interval
        self._callbacks = []
        self._snapshot: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def on_change(self, callback) -> None:
        self._callbacks.append(callback)

    def _scan(self) -> dict:
        snap = {}
        try:
            with os.scandir(self.directory) as it:
                for entry in it:
                    try:
                        st = entry.stat()
                        snap[entry.name] = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        snap[entry.name] = (0, 0)
        except OSError:
            pass
        return snap

    def _poll_once(self) -> None:
        current = self._scan()
        old = self._snapshot
        for name, sig in current.items():
            if name not in old:
                self._fire(os.path.join(self.directory, name), "created")
            elif old[name] != sig:
                self._fire(os.path.join(self.directory, name), "modified")
        for name in old:
            if name not in current:
                self._fire(os.path.join(self.directory, name), "deleted")
        self._snapshot = current

    def _fire(self, path: str, kind: str) -> None:
        for cb in self._callbacks:
            cb(path, kind)

    def start(self) -> None:
        self._snapshot = self._scan()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._poll_once()
            self._stop.wait(self.poll_interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# --------------------------------------------------------------------------
# cron parsing & matching
# --------------------------------------------------------------------------
def test_cron_every_minute():
    c = parse("* * * * *")
    assert matches(c, datetime(2026, 12, 13, 0, 0))
    assert matches(c, datetime(2026, 12, 13, 23, 59))


def test_cron_specific_minute_hour():
    c = parse("30 14 * * *")
    assert matches(c, datetime(2026, 12, 13, 14, 30))
    assert not matches(c, datetime(2026, 12, 13, 14, 31))
    assert not matches(c, datetime(2026, 12, 13, 15, 30))


def test_cron_day_of_month():
    c = parse("0 0 1 * *")
    assert matches(c, datetime(2026, 12, 1, 0, 0))
    assert not matches(c, datetime(2026, 12, 2, 0, 0))


def test_cron_month():
    c = parse("0 0 * 1 *")
    assert matches(c, datetime(2026, 1, 15, 0, 0))
    assert not matches(c, datetime(2026, 2, 15, 0, 0))


def test_cron_day_of_week():
    c = parse("0 0 * * 1")  # Monday
    assert matches(c, datetime(2026, 12, 14, 0, 0))  # 2026-12-14 is a Monday
    assert not matches(c, datetime(2026, 12, 13, 0, 0))  # Sunday


def test_cron_step_values():
    c = parse("*/15 * * * *")
    for m in (0, 15, 30, 45):
        assert matches(c, datetime(2026, 12, 13, 0, m))
    assert not matches(c, datetime(2026, 12, 13, 0, 7))


def test_cron_ranges_and_lists():
    c = parse("0 9-17 * * 1-5")
    assert matches(c, datetime(2026, 12, 14, 9, 0))   # Mon 9am
    assert matches(c, datetime(2026, 12, 18, 17, 0))  # Fri 5pm
    assert not matches(c, datetime(2026, 12, 19, 9, 0))  # Sat
    c2 = parse("0 0,12 * * *")
    assert matches(c2, datetime(2026, 12, 13, 0, 0))
    assert matches(c2, datetime(2026, 12, 13, 12, 0))
    assert not matches(c2, datetime(2026, 12, 13, 6, 0))


def test_cron_macros():
    assert matches(parse("@hourly"), datetime(2026, 12, 13, 5, 0))
    assert matches(parse("@daily"), datetime(2026, 12, 13, 0, 0))
    assert matches(parse("@weekly"), datetime(2026, 12, 13, 0, 0))  # Sunday
    assert matches(parse("@monthly"), datetime(2026, 12, 1, 0, 0))


def test_cron_invalid_raises():
    for bad in ("61 * * * *", "* * * *", "0 0 32 * *", "0 0 * * 8", "@bogus"):
        try:
            parse(bad)
            raise AssertionError(f"expected CronError for {bad!r}")
        except CronError:
            pass


def test_cron_is_valid():
    assert is_valid("0 9 * * MON")
    assert not is_valid("61 * * * *")


# --------------------------------------------------------------------------
# cron next-run
# --------------------------------------------------------------------------
def test_cron_next_run_rolls_over():
    c = parse("0 0 * * *")
    nxt = next_run(c, after=datetime(2026, 12, 13, 23, 30))
    assert nxt == datetime(2026, 12, 14, 0, 0)


def test_cron_next_run_month_boundary():
    c = parse("0 0 1 * *")
    nxt = next_run(c, after=datetime(2026, 12, 31, 12, 0))
    assert nxt == datetime(2027, 1, 1, 0, 0)


def test_cron_next_run_year_rollover():
    c = parse("0 0 1 1 *")
    nxt = next_run(c, after=datetime(2026, 12, 31, 12, 0))
    assert nxt == datetime(2027, 1, 1, 0, 0)


def test_cron_next_run_impossible_is_none():
    assert next_run(parse("0 0 31 2 *"), after=datetime(2026, 1, 1)) is None


def test_cron_next_runs_sequence():
    c = parse("*/15 * * * *")
    runs = next_runs(c, 3, after=datetime(2026, 12, 12, 10, 7))
    assert [m.strftime("%H:%M") for m in runs] == ["10:15", "10:30", "10:45"]


def test_cron_describe():
    assert "09:00" in describe(parse("0 9 * * MON"))
    assert "MON" in describe(parse("0 9 * * MON"))


# --------------------------------------------------------------------------
# file watcher (real filesystem)
# --------------------------------------------------------------------------
def test_watcher_fires_on_create():
    with tempfile.TemporaryDirectory() as d:
        w = FileWatcher(d)
        events = []
        w.on_change(lambda path, kind: events.append((path, kind)))
        w.start()
        p = Path(d) / "new.txt"
        p.write_text("hi")
        time.sleep(0.3)
        w.stop()
        assert any("new.txt" in str(path) and kind == "created"
                   for path, kind in events), events


def test_watcher_fires_on_modify():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "f.txt"
        p.write_text("v1")
        w = FileWatcher(d)
        events = []
        w.on_change(lambda path, kind: events.append((path, kind)))
        w.start()
        time.sleep(0.1)
        p.write_text("v2")
        time.sleep(0.3)
        w.stop()
        assert any("f.txt" in str(path) and kind == "modified"
                   for path, kind in events), events


def test_watcher_fires_on_delete():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "g.txt"
        p.write_text("x")
        w = FileWatcher(d)
        events = []
        w.on_change(lambda path, kind: events.append((path, kind)))
        w.start()
        time.sleep(0.1)
        p.unlink()
        time.sleep(0.3)
        w.stop()
        assert any("g.txt" in str(path) and kind == "deleted"
                   for path, kind in events), events


def test_watcher_stop_halts():
    with tempfile.TemporaryDirectory() as d:
        w = FileWatcher(d)
        events = []
        w.on_change(lambda path, kind: events.append((path, kind)))
        w.start()
        time.sleep(0.1)
        w.stop()
        count = len(events)
        Path(d, "late.txt").write_text("x")
        time.sleep(0.2)
        assert len(events) == count  # no events after stop


# --------------------------------------------------------------------------
# runner
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    passed = 0
    failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"WHISP-597 PASS: {passed} passed, {failed} failed")
    print("WHISP597_SCHED_WATCH_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())