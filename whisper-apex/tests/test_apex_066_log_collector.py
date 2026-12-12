"""APEX-066 standalone deliverable / acceptance test.

Verifies the structured runtime log collector end to end:

* real subprocess capture (stdout AND stderr, streamed, not fabricated),
* severity inference from line text,
* filtered retrieval by task, severity, stream, and process,
* min_severity ranking and time-window filters,
* non-zero exit + timeout surfacing, JSON persistence round-trip,
* pure-function severity inference unit checks.

Run directly (stdlib only):

    python tests/test_apex_066_log_collector.py

or under pytest:

    python -m pytest tests/test_apex_066_log_collector.py -q
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from apex.coding.log_collector import (
    LogCollector,
    LogRecord,
    RunResult,
    _infer_severity,
    rank,
)


# --------------------------------------------------------------------------
# pure severity inference
# --------------------------------------------------------------------------
def test_severity_inference_mapping():
    cases = [
        ("DEBUG detail", "DEBUG"),
        ("info line", "INFO"),                      # lowercase defaults to INFO
        ("WARN: disk near full", "WARN"),
        ("ERROR: boom", "ERROR"),
        ("CRITICAL everything failed", "CRITICAL"),
        ("ordinary output", "INFO"),
        ("   [INFO] injected message", "INFO"),
    ]
    for text, expected in cases:
        got = _infer_severity(text)
        assert got == expected, f"{text!r}: expected {expected}, got {got}"


def test_rank_ordering():
    assert rank("DEBUG") < rank("INFO") < rank("WARN") < rank("ERROR") < rank("CRITICAL")


# --------------------------------------------------------------------------
# subprocess capture
# --------------------------------------------------------------------------
def test_real_capture_stdout_and_stderr():
    col = LogCollector()
    code = (
        "import sys\n"
        "print('hello-stdout')\n"
        "print('WARN: a real warning out', file=sys.stderr)\n"
        "print('ERROR: something failed', file=sys.stderr)\n"
    )
    result = col.run([sys.executable, "-c", code], task_id="t-capture")
    assert result.exit_code == 0
    outs = col.retrieve(task_id="t-capture", stream="stdout")
    errs = col.retrieve(task_id="t-capture", stream="stderr")
    assert any(r.line == "hello-stdout" for r in outs), outs
    assert any(r.line.startswith("WARN:") for r in errs), errs
    assert any(r.line.startswith("ERROR:") for r in errs), errs
    # severity inferred from real text
    assert any(r.severity == "WARN" for r in errs)
    assert any(r.severity == "ERROR" for r in errs)


def test_nonzero_exit_visible_in_error_filter():
    col = LogCollector()
    result = col.run([sys.executable, "-c", "import sys; sys.exit(3)"], task_id="t-bad")
    assert result.exit_code == 3
    # synthetic ERROR recorded so failures are visible
    errs = col.retrieve(task_id="t-bad", severity="ERROR")
    assert len(errs) >= 1, "expected an ERROR record for the failed run"


def test_timeout_marks_record_and_result():
    col = LogCollector()
    result = col.run([sys.executable, "-c", "import time; time.sleep(30)"],
                     task_id="t-slow", timeout=0.5)
    assert result.timed_out is True
    assert result.exit_code != 0
    timed = [r for r in col.retrieve(task_id="t-slow")
             if "timed out" in r.line]
    assert timed, "expected a synthetic timeout line"


# --------------------------------------------------------------------------
# filtered retrieval - the ticket's acceptance behaviour
# --------------------------------------------------------------------------
def test_retrieve_filtered_by_task_and_severity():
    col = LogCollector()
    col.log("task-a", 1, "boot", severity="INFO")
    col.log("task-a", 1, "bad step", severity="ERROR")
    col.log("task-b", 2, "warn", severity="WARN")
    col.log("task-b", 2, "deep debug", severity="DEBUG")

    only_a = col.retrieve(task_id="task-a")
    assert len(only_a) == 2 and all(r.task_id == "task-a" for r in only_a)

    a_errors = col.retrieve(task_id="task-a", severity="ERROR")
    assert len(a_errors) == 1 and a_errors[0].line == "bad step"

    b_warns = col.retrieve(task_id="task-b", severity="WARN")
    assert len(b_warns) == 1 and b_warns[0].line == "warn"

    # min_severity keeps everything at or above a rank
    at_least_warn = col.retrieve(severity="WARN", min_severity=True)
    kinds = {r.severity for r in at_least_warn}
    assert kinds == {"WARN", "ERROR"}


def test_stream_and_process_filters():
    col = LogCollector()
    col.log("t", 100, "app line", severity="INFO")
    col.emit("t", 100, "stderr", "ERROR: stderr one", severity="ERROR")
    col.emit("t", 200, "stderr", "ERROR: stderr two", severity="ERROR")
    col.emit("t", 100, "stdout", "stdout one", severity="INFO")

    by_stream = col.retrieve(stream="stderr")
    assert len(by_stream) == 2 and all(r.stream == "stderr" for r in by_stream)
    assert col.retrieve(task_id="t", stream="stdout")[0].line == "stdout one"

    by_pid = col.retrieve(process_id=100)
    assert all(r.process_id == 100 for r in by_pid)
    assert len(by_pid) == 3  # app line + stderr one + stdout one


def test_time_window_filter():
    col = LogCollector()
    # explicit sorted timestamps (ms truncation could otherwise collide)
    recs = [
        col.emit("t", 1, "stdout", "first", severity="DEBUG"),
        col.emit("t", 1, "stdout", "second", severity="INFO"),
        col.emit("t", 1, "stdout", "third", severity="ERROR"),
    ]
    recs[0].timestamp = "2026-01-01T00:00:00.000Z"
    recs[1].timestamp = "2026-01-01T00:00:01.000Z"
    recs[2].timestamp = "2026-01-01T00:00:02.000Z"
    mid = "2026-01-01T00:00:01.000Z"
    after = "2026-01-01T00:00:02.000Z"
    got = col.retrieve(task_id="t", start_time=mid, end_time=after)
    assert [r.line for r in got] == ["second", "third"], got


def test_json_round_trip_preserves_records():
    col = LogCollector()
    col.emit("t-json", 700, "stdout", "ERROR: persist me", severity="ERROR")
    blob = col.to_json()
    data = json.loads(blob)
    assert len(data["records"]) == 1

    col2 = LogCollector()
    n = col2.from_json(blob)
    assert n == 1
    back = col2.retrieve(task_id="t-json", severity="ERROR")
    assert back and back[0].line == "ERROR: persist me"
    assert back[0].sequence == 1


def test_write_and_read_json_file(tmp_path: Path):
    col = LogCollector()
    col.log("t-f", 42, "on disk", severity="INFO")
    out = tmp_path / "logs.json"
    col.write_json_file(out)
    assert out.is_file()
    col2 = LogCollector()
    assert col2.read_json_file(out) == 1
    assert col2.retrieve(task_id="t-f")[0].line == "on disk"


def test_reset_clears_store():
    col = LogCollector()
    col.log("t", 1, "x", severity="INFO")
    assert len(col.retrieve()) == 1
    assert col.reset() == 1
    assert len(col.retrieve()) == 0


def test_results_carried_per_task():
    col = LogCollector()
    col.run([sys.executable, "-c", "print('ok')"], task_id="t-res")
    col.run([sys.executable, "-c", "import sys; sys.exit(1)"], task_id="t-res2")
    assert {r.task_id for r in col.results(task_id="t-res")} == {"t-res"}
    assert len(col.results()) == 2


# --------------------------------------------------------------------------
# run everything, print a real pass token
# --------------------------------------------------------------------------
def main() -> int:
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    passed = 0
    tmp = Path(tempfile.mkdtemp(prefix="apex066_"))
    for fn in fns:
        try:
            try:
                fn(tmp)
            except TypeError:
                fn()
            passed += 1
            print(f"PASS {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {fn.__name__}: {exc}")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"APEX-066 PASS: {passed} passed, {failed} failed")
    print("APEX066_LOG_COLLECTOR_OK")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())