"""Tests for APEX2-064-R2: MCP crash recovery and orphan-process reaper."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.mcp_client.process_reaper import (  # noqa: E402
    STATUS_CLEAN_EXIT,
    STATUS_GAVE_UP,
    ProcessRegistry,
    pid_alive,
    reap_orphans,
    supervise,
    terminate_pid,
)

PY = sys.executable
SLEEP_FOREVER = [PY, "-c", "import time; time.sleep(600)"]


def dead_pid() -> int:
    """pid of a real process that has already exited."""
    p = subprocess.Popen([PY, "-c", "pass"])
    p.wait()
    return p.pid


@pytest.fixture
def sleeper():
    procs = []

    def start():
        p = subprocess.Popen(SLEEP_FOREVER)
        procs.append(p)
        return p

    yield start
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait()


def test_pid_alive_true_for_self_and_false_for_exited_child():
    import os
    assert pid_alive(os.getpid())
    assert not pid_alive(dead_pid())


def test_pid_alive_rejects_nonpositive():
    assert not pid_alive(0)
    assert not pid_alive(-5)


def test_terminate_stops_a_real_process(sleeper):
    child = sleeper()
    assert pid_alive(child.pid)
    assert terminate_pid(child.pid)
    child.wait(timeout=10)
    assert not pid_alive(child.pid)


def test_registry_round_trip_and_no_temp_leftover(tmp_path):
    reg = ProcessRegistry(tmp_path / "mcp_procs.json")
    reg.add(1111, 2222, "alpha")
    reg.add(3333, 2222, "beta")
    entries = reg.load()
    assert sorted((e.pid, e.owner_pid, e.name) for e in entries) == [
        (1111, 2222, "alpha"), (3333, 2222, "beta")]
    assert json.loads((tmp_path / "mcp_procs.json").read_text(encoding="utf-8"))
    assert not list(tmp_path.glob("*.tmp"))


def test_registry_remove_and_corrupt_file_raises(tmp_path):
    reg = ProcessRegistry(tmp_path / "r.json")
    reg.add(5, 6, "x")
    reg.remove(5)
    assert reg.load() == []
    (tmp_path / "r.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        reg.load()


def test_reap_kills_server_whose_owner_died(tmp_path, sleeper):
    child = sleeper()
    reg = ProcessRegistry(tmp_path / "procs.json")
    reg.add(child.pid, dead_pid(), "orphan")
    report = reap_orphans(reg)
    assert report.killed == [child.pid]
    child.wait(timeout=10)
    assert not pid_alive(child.pid)
    assert reg.load() == []


def test_reap_keeps_server_whose_owner_is_alive(tmp_path, sleeper):
    import os
    child = sleeper()
    reg = ProcessRegistry(tmp_path / "procs.json")
    reg.add(child.pid, os.getpid(), "live")
    try:
        report = reap_orphans(reg)
        assert report.kept == [child.pid]
        assert report.killed == []
        assert pid_alive(child.pid)
        assert [e.pid for e in reg.load()] == [child.pid]
    finally:
        child.kill()
        child.wait()


def test_reap_drops_entries_for_processes_that_already_exited(tmp_path):
    reg = ProcessRegistry(tmp_path / "procs.json")
    gone = dead_pid()
    reg.add(gone, dead_pid(), "ghost")
    report = reap_orphans(reg)
    assert report.dropped_dead == [gone]
    assert report.killed == []
    assert reg.load() == []


def test_reap_with_mixed_entries(tmp_path, sleeper):
    import os
    orphan = sleeper()
    live = sleeper()
    reg = ProcessRegistry(tmp_path / "procs.json")
    reg.add(orphan.pid, dead_pid(), "orphan")
    reg.add(live.pid, os.getpid(), "live")
    try:
        report = reap_orphans(reg)
        assert report.killed == [orphan.pid]
        assert report.kept == [live.pid]
        assert [e.pid for e in reg.load()] == [live.pid]
    finally:
        live.kill()
        live.wait()


def test_supervise_clean_exit_is_not_restarted(tmp_path):
    result = supervise([PY, "-c", "import sys; sys.exit(0)"], max_restarts=5, backoff_s=0)
    assert result.status == STATUS_CLEAN_EXIT
    assert result.restarts == 0
    assert result.exit_codes == [0]


def test_supervise_restarts_crashing_server_then_gives_up():
    result = supervise([PY, "-c", "import sys; sys.exit(3)"], max_restarts=2, backoff_s=0)
    assert result.status == STATUS_GAVE_UP
    assert result.restarts == 2
    assert result.exit_codes == [3, 3, 3]


def test_supervise_recovers_when_a_later_run_succeeds(tmp_path):
    marker = tmp_path / "count.txt"
    script = (
        "import sys, pathlib\n"
        f"p = pathlib.Path(r'{marker}')\n"
        "n = int(p.read_text()) if p.exists() else 0\n"
        "p.write_text(str(n + 1))\n"
        "sys.exit(0 if n >= 2 else 7)\n"
    )
    result = supervise([PY, "-c", script], max_restarts=5, backoff_s=0)
    assert result.status == STATUS_CLEAN_EXIT
    assert result.exit_codes == [7, 7, 0]
    assert result.restarts == 2


def test_supervise_records_child_in_registry_while_running(tmp_path):
    import os
    reg = ProcessRegistry(tmp_path / "procs.json")
    seen = []
    script = (
        "import sys, time, pathlib\n"
        "time.sleep(0.5)\n"
        "sys.exit(0)\n"
    )

    original_add = reg.add

    def spy_add(pid, owner, name):
        seen.append((pid, owner, name))
        return original_add(pid, owner, name)

    reg.add = spy_add
    result = supervise([PY, "-c", script], max_restarts=0, backoff_s=0, registry=reg, name="svc")
    assert result.status == STATUS_CLEAN_EXIT
    assert len(seen) == 1
    pid, owner, name = seen[0]
    assert owner == os.getpid() and name == "svc"
    assert reg.load() == []


def test_end_to_end_crash_then_reap(tmp_path):
    """A launcher dies with a live server still registered; reaping cleans it up."""
    reg = ProcessRegistry(tmp_path / "procs.json")
    launcher = subprocess.Popen([PY, "-c", "import time; time.sleep(600)"])
    server = subprocess.Popen(SLEEP_FOREVER)
    reg.add(server.pid, launcher.pid, "e2e")
    try:
        launcher.kill()
        launcher.wait()
        report = reap_orphans(reg)
        assert report.killed == [server.pid]
        server.wait(timeout=10)
        assert not pid_alive(server.pid)
    finally:
        if server.poll() is None:
            server.kill()
            server.wait()

