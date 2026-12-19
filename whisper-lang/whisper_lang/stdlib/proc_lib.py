"""Read-only process snapshots and resource samples using the psutil OS backend."""

from __future__ import annotations

import sys

if __name__ == "__main__" and sys.path:
    sys.path.pop(0)

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dataclasses import dataclass
import math
import os
import threading
import time

import psutil

__all__ = ["ProcessSnapshot", "ProcessIssue", "ProcessListing", "ResourceSample",
           "snapshot", "list_processes", "monitor"]


@dataclass(frozen=True)
class ProcessSnapshot:
    pid: int
    name: str
    ppid: int
    status: str
    create_time: float
    rss: int
    vms: int
    cpu_seconds: float
    threads: int


@dataclass(frozen=True)
class ProcessIssue:
    pid: int
    code: str
    message: str


@dataclass(frozen=True)
class ProcessListing:
    processes: tuple[ProcessSnapshot, ...]
    issues: tuple[ProcessIssue, ...]


@dataclass(frozen=True)
class ResourceSample:
    before: ProcessSnapshot
    after: ProcessSnapshot
    elapsed: float
    cpu_percent: float
    rss_delta: int


def _pid(pid: int | None) -> int:
    if pid is None:
        return os.getpid()
    if type(pid) is not int or pid <= 0:
        raise ValueError("pid must be a positive integer or None")
    return pid


def _snapshot(process: psutil.Process) -> ProcessSnapshot:
    with process.oneshot():
        memory = process.memory_info()
        cpu = process.cpu_times()
        return ProcessSnapshot(
            process.pid, process.name(), process.ppid(), process.status(),
            process.create_time(), memory.rss, memory.vms,
            cpu.user + cpu.system, process.num_threads(),
        )


def snapshot(pid: int | None = None) -> ProcessSnapshot:
    """Snapshot one process; missing or inaccessible processes raise OS errors."""
    return _snapshot(psutil.Process(_pid(pid)))


def list_processes(name: str | None = None) -> ProcessListing:
    """List accessible processes, with explicit issues for protected/exited PIDs.

    ``name`` is an optional case-insensitive substring, not a command-line match.
    The snapshot deliberately does not collect command arguments or credentials.
    """
    if name is not None and not isinstance(name, str):
        raise TypeError("name must be a string or None")
    processes, issues = [], []
    for process in psutil.process_iter():
        try:
            record = _snapshot(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as exc:
            issues.append(ProcessIssue(process.pid, type(exc).__name__, str(exc)))
            continue
        if name is None or name.casefold() in record.name.casefold():
            processes.append(record)
    return ProcessListing(tuple(sorted(processes, key=lambda row: row.pid)),
                          tuple(sorted(issues, key=lambda row: row.pid)))


def monitor(pid: int | None = None, interval: float = 0.1) -> ResourceSample:
    """Measure CPU-time delta and RSS over a real wall-clock interval.

    CPU percent can exceed 100 for a process using multiple cores. No process is
    stopped, signalled or modified, and PID reuse invalidates the sample.
    """
    if isinstance(interval, bool) or not isinstance(interval, (int, float)):
        raise TypeError("interval must be numeric seconds")
    if interval <= 0 or interval > threading.TIMEOUT_MAX or not math.isfinite(interval):
        raise ValueError("interval must be finite, positive and within thread timeout limits")
    started = time.monotonic()
    before = snapshot(pid)
    time.sleep(interval)
    after = snapshot(before.pid)
    elapsed = time.monotonic() - started
    if before.create_time != after.create_time:
        raise RuntimeError("process identity changed during sample (PID reuse)")
    cpu_delta = after.cpu_seconds - before.cpu_seconds
    if cpu_delta < 0:
        raise RuntimeError("process CPU counter decreased during sample")
    return ResourceSample(before, after, elapsed, cpu_delta * 100 / elapsed,
                          after.rss - before.rss)


def main() -> int:
    import pytest
    result = pytest.main([str(ROOT / "tests" / "v04" / "test_whisp_575_proc.py"), "-q"])
    if result == 0:
        print("WHISP575_PROC_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
