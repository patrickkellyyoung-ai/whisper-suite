"""MCP server crash recovery and orphan-process reaper for Windows (APEX2-064-R2).

Two jobs:

1. ProcessRegistry keeps a JSON file on disk listing every MCP server process
   that APEX started, together with the pid of the APEX process that owns it.
   Writes are atomic (temp file + os.replace), so a crash mid-write cannot
   corrupt the registry.

2. reap_orphans() finds entries whose owner has died and kills the server
   they left behind. Without this, a crashed APEX leaves MCP servers holding
   ports and file locks. supervise() restarts a server that exits non-zero,
   with a cap on restarts and a backoff between them.

Liveness and termination use kernel32 directly on Windows (OpenProcess,
GetExitCodeProcess, TerminateProcess), because os.kill(pid, 0) is not a
reliable liveness probe there. Other platforms fall back to os.kill.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional

IS_WINDOWS = os.name == "nt"

STATUS_GAVE_UP = "gave_up"
STATUS_CLEAN_EXIT = "clean_exit"
STATUS_STOPPED = "stopped"


if IS_WINDOWS:
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    _PROCESS_TERMINATE = 0x0001
    _STILL_ACTIVE = 259

    _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _k32.OpenProcess.restype = wintypes.HANDLE
    _k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    _k32.GetExitCodeProcess.restype = wintypes.BOOL
    _k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _k32.TerminateProcess.restype = wintypes.BOOL
    _k32.CloseHandle.argtypes = [wintypes.HANDLE]
    _k32.CloseHandle.restype = wintypes.BOOL


def pid_alive(pid: int) -> bool:
    """True if a process with this pid exists and has not exited."""
    if pid <= 0:
        return False
    if IS_WINDOWS:
        handle = _k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not _k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == _STILL_ACTIVE
        finally:
            _k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_pid(pid: int) -> bool:
    """Forcefully end a process. Returns True if it was stopped or already gone."""
    if not pid_alive(pid):
        return True
    if IS_WINDOWS:
        handle = _k32.OpenProcess(_PROCESS_TERMINATE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            if not _k32.TerminateProcess(handle, 1):
                return False
        finally:
            _k32.CloseHandle(handle)
    else:
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            return True
    for _ in range(50):
        if not pid_alive(pid):
            return True
        time.sleep(0.02)
    return not pid_alive(pid)


@dataclass
class RegistryEntry:
    pid: int
    owner_pid: int
    name: str
    started_at: float


class ProcessRegistry:
    """Atomic JSON registry of MCP server processes."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> List[RegistryEntry]:
        if not self.path.exists():
            return []
        raw = json.loads(self.path.read_text(encoding="utf-8") or "[]")
        return [RegistryEntry(**item) for item in raw]

    def save(self, entries: List[RegistryEntry]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps([asdict(e) for e in entries], indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def add(self, pid: int, owner_pid: int, name: str) -> RegistryEntry:
        entries = [e for e in self.load() if e.pid != pid]
        entry = RegistryEntry(pid=pid, owner_pid=owner_pid, name=name, started_at=time.time())
        entries.append(entry)
        self.save(entries)
        return entry

    def remove(self, pid: int) -> None:
        self.save([e for e in self.load() if e.pid != pid])


@dataclass
class ReapReport:
    killed: List[int]
    kept: List[int]
    dropped_dead: List[int]
    failed: List[int]


def reap_orphans(registry: ProcessRegistry, owner_alive: Callable[[int], bool] = pid_alive) -> ReapReport:
    """Kill servers whose owning APEX process is gone; forget entries that already exited.

    A server whose owner is still alive is kept. Registry entries are rewritten
    to contain only the servers still running and still owned.
    """
    killed, kept, dropped, failed = [], [], [], []
    survivors: List[RegistryEntry] = []
    for entry in registry.load():
        if not pid_alive(entry.pid):
            dropped.append(entry.pid)
            continue
        if owner_alive(entry.owner_pid):
            kept.append(entry.pid)
            survivors.append(entry)
            continue
        if terminate_pid(entry.pid):
            killed.append(entry.pid)
        else:
            failed.append(entry.pid)
            survivors.append(entry)
    registry.save(survivors)
    return ReapReport(killed=killed, kept=kept, dropped_dead=dropped, failed=failed)


@dataclass
class SuperviseResult:
    status: str
    restarts: int
    exit_codes: List[int]


def supervise(
    argv: List[str],
    max_restarts: int = 3,
    backoff_s: float = 0.05,
    registry: Optional[ProcessRegistry] = None,
    name: str = "mcp-server",
    max_runs: Optional[int] = None,
) -> SuperviseResult:
    """Run a server command, restarting it after each non-zero exit.

    Gives up after max_restarts restarts. A zero exit ends supervision as a
    clean exit. If a registry is given, each live child is recorded against
    this process so that reap_orphans can clean it up after a crash.
    max_runs caps the total number of launches, mainly for tests.
    """
    exit_codes: List[int] = []
    restarts = 0
    runs = 0
    while True:
        proc = subprocess.Popen(argv)
        runs += 1
        if registry is not None:
            registry.add(proc.pid, os.getpid(), name)
        code = proc.wait()
        if registry is not None:
            registry.remove(proc.pid)
        exit_codes.append(code)
        if code == 0:
            return SuperviseResult(STATUS_CLEAN_EXIT, restarts, exit_codes)
        if restarts >= max_restarts:
            return SuperviseResult(STATUS_GAVE_UP, restarts, exit_codes)
        if max_runs is not None and runs >= max_runs:
            return SuperviseResult(STATUS_STOPPED, restarts, exit_codes)
        restarts += 1
        time.sleep(backoff_s * restarts)


def main() -> int:
    """Run the APEX2-064-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess as sp

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_064_process_reaper.py"
    res = sp.run([sys.executable, "-m", "pytest", "-q", str(suite)], capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-064-R2 PASS: MCP crash recovery and orphan reaper verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
