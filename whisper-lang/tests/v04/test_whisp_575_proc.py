"""Read actual OS processes and measure a real CPU-consuming child."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import psutil
import pytest

from whisper_lang.stdlib.proc_lib import list_processes, monitor, snapshot
from whisper_lang.vm.full_runtime import run_whisper_program


def test_current_process_and_actual_process_list():
    current = snapshot()
    assert current.pid == os.getpid()
    assert current.ppid == os.getppid()
    assert current.rss > 0 and current.vms > 0 and current.threads > 0
    assert current.cpu_seconds >= 0 and current.name
    listing = list_processes()
    assert current.pid in [process.pid for process in listing.processes]
    assert all(issue.code and issue.message for issue in listing.issues)
    filtered = list_processes(current.name.upper())
    assert current.pid in [process.pid for process in filtered.processes]
    assert all(current.name.casefold() in process.name.casefold() for process in filtered.processes)


def test_real_child_memory_cpu_and_cleanup():
    source = (
        "import time\n"
        "data = bytearray(16 * 1024 * 1024)\n"
        "print('READY', flush=True)\n"
        "end = time.monotonic() + 5\n"
        "while time.monotonic() < end:\n"
        "    sum(range(2000))\n"
    )
    child = subprocess.Popen([sys.executable, "-u", "-c", source], stdout=subprocess.PIPE,
                             text=True)
    try:
        assert child.stdout.readline().strip() == "READY"
        result = monitor(child.pid, 0.2)
        assert result.before.pid == result.after.pid == child.pid
        assert result.before.rss > 16 * 1024 * 1024
        assert result.after.cpu_seconds > result.before.cpu_seconds
        assert result.cpu_percent > 0
        assert result.elapsed >= 0.2
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
        child.stdout.close()
    assert not psutil.pid_exists(child.pid)
    with pytest.raises(psutil.NoSuchProcess):
        snapshot(child.pid)


@pytest.mark.parametrize("pid", [-1, 0, True, "123"])
def test_invalid_pids_are_explicit(pid):
    with pytest.raises(ValueError):
        snapshot(pid)


@pytest.mark.parametrize("interval,error", [
    (0, ValueError), (-1, ValueError), (float("nan"), ValueError),
    (float("inf"), ValueError), (10**500, ValueError),
    (False, TypeError), ("0.1", TypeError),
])
def test_invalid_monitor_intervals(interval, error):
    with pytest.raises(error):
        monitor(interval=interval)


def test_real_whisper_import():
    result, _, _ = run_whisper_program(
        "import std.proc as proc\nfn main():\n    return proc.snapshot().pid\n",
        capture_stdout=True,
    )
    assert result == os.getpid()
