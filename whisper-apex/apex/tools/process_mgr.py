"""Child process manager for Whisper APEX."""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence


@dataclass
class ManagedProcess:
    """Handle to a managed child process."""

    pid: int
    proc: subprocess.Popen[str]

    def is_running(self) -> bool:
        return self.proc.poll() is None

    def returncode(self) -> Optional[int]:
        return self.proc.poll()


class ProcessManager:
    """Start, monitor, stream output from, and cleanly terminate process trees."""

    def __init__(self) -> None:
        self._processes: dict[int, ManagedProcess] = {}

    def start(
        self,
        cmd: Sequence[str],
        cwd: Optional[str] = None,
        env: Optional[dict[str, str]] = None,
    ) -> ManagedProcess:
        proc = subprocess.Popen(
            list(cmd),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        mp = ManagedProcess(pid=proc.pid, proc=proc)
        self._processes[proc.pid] = mp
        return mp

    def stream_output(self, pid: int) -> Iterator[str]:
        mp = self._processes[pid]
        if mp.proc.stdout is None:
            return
        for line in mp.proc.stdout:
            yield line.rstrip("\r\n")

    def terminate_tree(self, pid: int, timeout: float = 5.0) -> int:
        """Terminate a process and all its children, returning the exit code."""
        mp = self._processes.get(pid)
        if mp is None:
            raise KeyError(f"Unknown pid: {pid}")
        if mp.proc.poll() is None:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True,
                    check=False,
                )
            else:
                mp.proc.terminate()
            try:
                mp.proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                mp.proc.kill()
                mp.proc.wait(timeout=timeout)
        if mp.proc.stdout is not None:
            mp.proc.stdout.close()
        return mp.proc.returncode if mp.proc.returncode is not None else -1

    def terminate_all(self) -> None:
        for pid in list(self._processes):
            self.terminate_tree(pid)


def main() -> int:
    mgr = ProcessManager()
    mp = mgr.start([sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(30)"])
    first_line = next(mgr.stream_output(mp.pid))
    assert first_line == "ready"
    assert mp.is_running()
    mgr.terminate_tree(mp.pid)
    assert not mp.is_running()
    print("APEX_032_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
