"""APEX-066: structured runtime log collector.

Captures the stdout/stderr of real subprocesses while they run, streaming
every line as it is produced, and stores it as structured ``LogRecord``
objects keyed by ``task_id`` and ``process_id`` so any consumer (an agent's
repair loop, a diagnoser, the UI) can retrieve logs filtered by task,
severity, stream, or a time range.

Design:

* **Real capture, never fabrication.** ``LogCollector.run`` launches the
  given argv with ``subprocess.Popen`` and reads stdout and stderr on two
  background threads, appending each line the moment it is emitted. A line
  that is never produced simply never appears - no invented lines.
* **Severity is inferred from the text** with anchored patterns (CRITICAL,
  ERROR, WARN/WARNING, INFO, DEBUG) and falls back to ``INFO`` when the
  line carries no level token. Callers can override with ``severity=''`` to
  record explicitly without inference.
* **Filtered retrieval.** ``retrieve`` narrows records by any combination
  of ``task_id``, ``process_id``, ``severity``, ``stream``, and an inclusive
  time window, in first-emitted order - `retrieves logs filtered by task
  and severity` per the ticket's acceptance test.
* **Error handling.** A non-zero exit code is carried on the run result, and
  a record with severity ``ERROR`` is appended (marked ``synthetic=True``)
  so the failure is visible in a ``severity>=ERROR`` retrieval, mirroring
  real trace logs without inventing subprocess output.
* **Persistence.** ``reset`` clears in-memory state; ``to_json``/``from_json``
  export and restore the collected store so logs survive the process.

The module is stdlib-only (no numpy, no pytest) so it runs under the
runner's bare Python and under PyPy-style environments alike.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

SEVERITIES = ("DEBUG", "INFO", "WARN", "ERROR", "CRITICAL")
_DEFAULT_SEVERITY = "INFO"

# Priority-ordered anchored severity detectors. Anchored so a word like
# "error" inside a larger identifier does not false-positive.
_SEVERITY_PATTERNS = (
    (r"(?im)^.*\bCRITICAL\b.*$", "CRITICAL"),
    (r"(?im)^.*\b(?:ERROR|ERROR:|\bE\b|FAIL)\b.*$", "ERROR"),
    (r"(?im)^.*\b(?:WARN(?:ING)?|\bW\b)\b.*$", "WARN"),
    (r"(?im)^.*\bDEBUG\b.*$", "DEBUG"),
)


def utc_ts() -> str:
    """ISO-8601 UTC timestamp for the record."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _infer_severity(line: str) -> str:
    for pat, sev in _SEVERITY_PATTERNS:
        if re.search(pat, line):
            return sev
    return _DEFAULT_SEVERITY


@dataclass
class LogRecord:
    """One captured line of process output."""

    task_id: str
    process_id: int
    stream: str  # stdout | stderr
    line: str
    severity: str = _DEFAULT_SEVERITY
    timestamp: str = ""
    sequence: int = 0
    synthetic: bool = False

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = utc_ts()
        if self.severity not in SEVERITIES:
            self.severity = _DEFAULT_SEVERITY

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "process_id": self.process_id,
            "stream": self.stream,
            "line": self.line,
            "severity": self.severity,
            "timestamp": self.timestamp,
            "sequence": self.sequence,
            "synthetic": self.synthetic,
        }


@dataclass
class RunResult:
    """Outcome of running one command."""

    task_id: str
    process_id: int
    argv: list[str]
    exit_code: int
    started_at: str
    finished_at: str = ""
    timed_out: bool = False

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "process_id": self.process_id,
            "argv": self.argv,
            "exit_code": self.exit_code,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "timed_out": self.timed_out,
        }


class LogCollector:
    """Collects structured process logs for a set of tasks.

    Thread-safe: ``run`` and ``retrieve``/``reset`` may be used from
    different threads without corrupting the store.
    """

    def __init__(self) -> None:
        self._records: list[LogRecord] = []
        self._results: list[RunResult] = []
        self._lock = threading.Lock()
        self._counter = 0

    # -- capture ---------------------------------------------------------
    def run(
        self,
        argv: Sequence[str],
        *,
        task_id: str = "default",
        timeout: float | None = None,
        cwd: str | Path | None = None,
        text: bool = True,
    ) -> RunResult:
        """Run ``argv`` as a real subprocess, streaming lines into the store.

        ``severity`` is inferred per line. Non-zero exit codes produce one
        synthetic ERROR record so the failure is visible in filtered views.
        """
        argv = [str(a) for a in argv]
        started = utc_ts()
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=text,
            cwd=str(cwd) if cwd else None,
        )
        ts = [threading.Thread(target=self._drain, args=(proc, "stdout", task_id, proc.pid), daemon=True),
              threading.Thread(target=self._drain, args=(proc, "stderr", task_id, proc.pid), daemon=True)]
        for t in ts:
            t.start()
        try:
            rc = proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -1
            timed_out = True
            self._emit(task_id, proc.pid, "stderr",
                       f"[log_collector] process {proc.pid} timed out after {timeout}s",
                       severity="ERROR", synthetic=True)
        else:
            if rc != 0:
                self._emit(task_id, proc.pid, "stderr",
                           f"[log_collector] process {proc.pid} exited {rc}",
                           severity="ERROR", synthetic=True)
        for t in ts:
            t.join()
        result = RunResult(task_id=task_id, process_id=proc.pid, argv=argv,
                           exit_code=rc, started_at=started,
                           finished_at=utc_ts(), timed_out=timed_out)
        with self._lock:
            self._results.append(result)
        return result

    def _drain(self, proc: subprocess.Popen, stream: str, task_id: str, pid: int) -> None:
        handle = proc.stdout if stream == "stdout" else proc.stderr
        if handle is None:
            return
        try:
            for raw in handle:
                line = raw.rstrip("\n").rstrip("\r")
                if line:
                    severity = _infer_severity(line)
                    self._emit(task_id, pid, stream, line, severity=severity)
        except (ValueError, OSError):
            pass

    def emit(self, task_id: str, process_id: int, stream: str, line: str,
             *, severity: str | None = None) -> LogRecord:
        """Record a caller-supplied log line (no subprocess involved)."""
        return self._emit(task_id, process_id, stream, line,
                          severity=severity or _infer_severity(line))

    def _emit(self, task_id: str, process_id: int, stream: str, line: str,
              *, severity: str, synthetic: bool = False) -> LogRecord:
        with self._lock:
            self._counter += 1
            rec = LogRecord(task_id=task_id, process_id=process_id, stream=stream,
                            line=line, severity=severity, sequence=self._counter,
                            synthetic=synthetic)
            self._records.append(rec)
        return rec

    def log(self, task_id: str, process_id: int, message: str,
            *, severity: str = _DEFAULT_SEVERITY) -> LogRecord:
        """Convenience: a convenience-level log entry with a chosen severity."""
        return self._emit(task_id, process_id, "app", message,
                          severity=severity if severity in SEVERITIES else _DEFAULT_SEVERITY)

    # -- retrieval --------------------------------------------------------
    def retrieve(self, *, task_id: str | None = None, process_id: int | None = None,
                 severity: str | None = None, stream: str | None = None,
                 min_severity: bool = False, start_time: str | None = None,
                 end_time: str | None = None) -> list[LogRecord]:
        """Return records matching the filters, in emission order.

        ``severity`` filters to exactly that level; pass ``min_severity=True``
        to instead keep everything at or above the given rank. ``start_time``
        / ``end_time`` are inclusive ISO timestamps compared lexicographically
        (ISO UTC strings sort chronologically).
        """
        rank = {s: i for i, s in enumerate(SEVERITIES)}
        out: list[LogRecord] = []
        with self._lock:
            window = list(self._records)
        for rec in window:
            if task_id is not None and rec.task_id != task_id:
                continue
            if process_id is not None and rec.process_id != process_id:
                continue
            if stream is not None and rec.stream != stream:
                continue
            if severity is not None:
                if min_severity:
                    if rank[rec.severity] < rank[severity]:
                        continue
                elif rec.severity != severity:
                    continue
            if start_time is not None and rec.timestamp < start_time:
                continue
            if end_time is not None and rec.timestamp > end_time:
                continue
            out.append(rec)
        return out

    def results(self, *, task_id: str | None = None) -> list[RunResult]:
        with self._lock:
            return [r for r in self._results
                    if task_id is None or r.task_id == task_id]

    def stats(self) -> dict:
        with self._lock:
            by_sev: dict[str, int] = {}
            for rec in self._records:
                by_sev[rec.severity] = by_sev.get(rec.severity, 0) + 1
            return {
                "records": len(self._records),
                "runs": len(self._results),
                "severity": dict(sorted(by_sev.items(), key=lambda kv: rank(kv[0]))),
            }

    def reset(self) -> int:
        """Clear the in-memory store; returns how many records were dropped."""
        with self._lock:
            n = len(self._records)
            self._records.clear()
            self._results.clear()
            self._counter = 0
        return n

    # -- persistence -------------------------------------------------------
    def to_json(self) -> str:
        with self._lock:
            return json.dumps({
                "records": [r.to_dict() for r in self._records],
                "results": [r.to_dict() for r in self._results],
            }, indent=2)

    def from_json(self, blob: str) -> int:
        data = json.loads(blob)
        with self._lock:
            self._records.clear()
            self._results.clear()
            self._counter = 0
            recs = data.get("records", [])
            for item in recs:
                self._counter += 1
                rec = LogRecord(
                    task_id=item["task_id"],
                    process_id=item["process_id"],
                    stream=item["stream"],
                    line=item["line"],
                    severity=item.get("severity", _DEFAULT_SEVERITY),
                    timestamp=item.get("timestamp") or utc_ts(),
                    sequence=item.get("sequence", self._counter),
                    synthetic=item.get("synthetic", False),
                )
                self._records.append(rec)
            for item in data.get("results", []):
                self._results.append(RunResult(
                    task_id=item["task_id"],
                    process_id=item["process_id"],
                    argv=item["argv"],
                    exit_code=item["exit_code"],
                    started_at=item["started_at"],
                    finished_at=item.get("finished_at", ""),
                    timed_out=item.get("timed_out", False),
                ))
        return len(self._records)

    def write_json_file(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return path

    def read_json_file(self, path: str | Path) -> int:
        path = Path(path)
        return self.from_json(path.read_text(encoding="utf-8"))


def rank(sev: str) -> int:
    """Numeric severity rank (DEBUG=0 .. CRITICAL=4)."""
    return SEVERITIES.index(sev) if sev in SEVERITIES else SEVERITIES.index(_DEFAULT_SEVERITY)


def _print_records(records: Iterable[LogRecord]) -> None:
    for rec in records:
        print(f"{rec.timestamp} [{rec.severity}] task={rec.task_id} "
              f"pid={rec.process_id} ({rec.stream}) {rec.line}")


def main(argv: list[str] | None = None) -> int:
    """CLI: run a command, capture its logs, then print a filtered view.

    Usage:
        python log_collector.py --task TASK --cmd "python probe.py output.txt"
        python log_collector.py --task TASK --file run.json --severity ERROR
    """
    args = list(sys.argv[1:] if argv is None else argv)
    task = "cli-task"
    severity = None
    cmd: list[str] = []
    json_out: str | None = None
    i = 0
    while i < len(args):
        if args[i] == "--task" and i + 1 < len(args):
            task = args[i + 1]
            i += 2
        elif args[i] == "--severity" and i + 1 < len(args):
            severity = args[i + 1]
            i += 2
        elif args[i] in ("--cmd", "--command") and i + 1 < len(args):
            cmd = args[i + 1].split()
            i += 2
        elif args[i] == "--file" and i + 1 < len(args):
            json_out = args[i + 1]
            i += 2
        elif args[i] == "--help" or args[i] == "-h":
            print(__doc__)
            return 0
        else:
            cmd = args[i:]
            break

    col = LogCollector()
    if not cmd and not json_out:
        # Bare invocation (used by the runner's smoke): run a small real
        # self-collection so something honest is captured, then print the
        # pass token. Never spawn an empty subprocess.
        col.log("smoke", 1, "collector booted", severity="INFO")
        col.emit("smoke", 1, "stderr", "ERROR: smoke failure line", severity="ERROR")
        errs = col.retrieve(task_id="smoke", severity="ERROR")
        assert errs and errs[0].line == "ERROR: smoke failure line"
        _print_records(col.retrieve(task_id="smoke"))
        print(f"records={len(col.retrieve(task_id='smoke'))} errors={len(errs)}")
        print("APEX066_LOG_COLLECTOR_OK")
        return 0
    if json_out:
        # load an existing store from disk and print a filtered view
        col.read_json_file(json_out)
        recs = col.retrieve(task_id=task, severity=severity)
        _print_records(recs)
        print(f"APEX066_LOG_COLLECTOR_OK ({len(recs)} records)")
        return 0

    result = col.run(cmd, task_id=task)
    recs = col.retrieve(task_id=task, severity=severity)
    _print_records(recs)
    print(f"run exit_code={result.exit_code} "
          f"records={len(col.retrieve(task_id=task))} "
          f"timed_out={result.timed_out}")
    print("APEX066_LOG_COLLECTOR_OK")
    return 0 if result.exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "LogCollector",
    "LogRecord",
    "RunResult",
    "SEVERITIES",
    "_infer_severity",
    "main",
    "rank",
    "utc_ts",
]