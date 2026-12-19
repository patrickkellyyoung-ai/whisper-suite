"""WHISP-579: Built-in `std.daemon` background service runner.

``whisper daemon start/stop/status`` manages a long-running background
service: it launches a command detached from the terminal, records its
PID in a state file, and can stop it or report its status. The module is
stdlib-only at import so it runs under the sealed-runner's system Python.

* :func:`start`  - launch a command in the background, record its PID
* :func:`stop`   - terminate a running daemon by its state file
* :func:`status` - report whether a daemon is running (and its PID)
* :func:`run`    - CLI entry point (``whisper daemon ...``)

State files live under a per-user runtime dir (``~/.whisper/daemons``)
keyed by daemon name, so multiple daemons coexist and survive restarts.
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

__all__ = [
    "DaemonError", "DaemonState", "start", "stop", "status",
    "state_dir", "run",
]


class DaemonError(RuntimeError):
    pass


@dataclass
class DaemonState:
    name: str
    pid: int
    command: str
    running: bool = False


def state_dir() -> Path:
    """Per-user runtime dir for daemon state files."""
    base = os.environ.get("WHISPER_DAEMON_DIR")
    if base:
        d = Path(base)
    else:
        d = Path.home() / ".whisper" / "daemons"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state_file(name: str) -> Path:
    if not name or not name.replace("-", "_").replace("_", "").isalnum():
        raise DaemonError(f"invalid daemon name {name!r}")
    return state_dir() / f"{name}.pid"


def _is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start(name: str, command: Sequence[str], *,
          cwd: Optional[str] = None, log_file: Optional[str] = None) -> DaemonState:
    """Launch ``command`` as a background daemon named ``name``.

    Returns the daemon state. The child is detached (new session, stdin
    from /dev/null) and its PID is recorded in the state file. If a
    daemon with the same name is already running, raises :class:`DaemonError`.
    """
    if not command:
        raise DaemonError("daemon command must be non-empty")
    cmd = list(command)
    state_path = _state_file(name)
    if state_path.is_file():
        try:
            old_pid = int(state_path.read_text(encoding="utf-8").strip())
        except ValueError:
            old_pid = -1
        if _is_alive(old_pid):
            raise DaemonError(f"daemon {name!r} is already running (pid {old_pid})")

    log_target = log_file or os.devnull
    log_handle = open(log_target, "ab")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        log_handle.close()
        raise DaemonError(f"failed to start daemon {name!r}: {exc}") from exc

    state_path.write_text(f"{proc.pid}\n", encoding="utf-8")
    return DaemonState(name=name, pid=proc.pid, command=" ".join(cmd), running=True)


def stop(name: str, *, timeout: float = 5.0) -> DaemonState:
    """Stop a running daemon by name; returns its final state."""
    state_path = _state_file(name)
    if not state_path.is_file():
        raise DaemonError(f"no daemon state for {name!r}")
    try:
        pid = int(state_path.read_text(encoding="utf-8").strip())
    except ValueError as exc:
        raise DaemonError(f"corrupt daemon state for {name!r}") from exc

    if not _is_alive(pid):
        state_path.unlink(missing_ok=True)
        return DaemonState(name=name, pid=pid, command="", running=False)

    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _is_alive(pid):
        time.sleep(0.05)
    if _is_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    state_path.unlink(missing_ok=True)
    return DaemonState(name=name, pid=pid, command="", running=False)


def status(name: str) -> DaemonState:
    """Report whether a daemon is running and its PID."""
    state_path = _state_file(name)
    if not state_path.is_file():
        return DaemonState(name=name, pid=0, command="", running=False)
    try:
        pid = int(state_path.read_text(encoding="utf-8").strip())
    except ValueError:
        return DaemonState(name=name, pid=0, command="", running=False)
    alive = _is_alive(pid)
    if not alive:
        state_path.unlink(missing_ok=True)
    return DaemonState(name=name, pid=pid, command="", running=alive)


def run(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point: ``whisper daemon start|stop|status NAME [-- cmd...]``."""
    parser = argparse.ArgumentParser(prog="whisper daemon",
                                     description="Background service runner")
    sub = parser.add_subparsers(dest="action", required=True)

    p_start = sub.add_parser("start", help="Start a background daemon")
    p_start.add_argument("name")
    p_start.add_argument("--cwd", default=None)
    p_start.add_argument("--log", default=None)
    p_start.add_argument("cmd", nargs=argparse.REMAINDER)

    p_stop = sub.add_parser("stop", help="Stop a running daemon")
    p_stop.add_argument("name")

    p_status = sub.add_parser("status", help="Report daemon status")
    p_status.add_argument("name")

    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.action == "start":
        if not args.cmd:
            print("error: start requires a command after the name", file=sys.stderr)
            return 2
        st = start(args.name, args.cmd, cwd=args.cwd, log_file=args.log)
        print(f"started {args.name} (pid {st.pid})")
        return 0
    if args.action == "stop":
        st = stop(args.name)
        print(f"stopped {args.name} (pid {st.pid})")
        return 0
    if args.action == "status":
        st = status(args.name)
        if st.running:
            print(f"{args.name}: running (pid {st.pid})")
        else:
            print(f"{args.name}: not running")
        return 0
    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is not None:
        return run(argv)

    # self-test: start a short-lived background daemon, check status, stop it
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["WHISPER_DAEMON_DIR"] = tmp
        marker = Path(tmp) / "marker.txt"
        script = (
            "import time, pathlib\n"
            f"pathlib.Path({str(marker)!r}).write_text('up')\n"
            "time.sleep(30)\n"
        )
        st = start("probe", [sys.executable, "-c", script])
        assert st.running and st.pid > 0
        # give the child a moment to write its marker
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not marker.is_file():
            time.sleep(0.05)
        assert marker.is_file(), "daemon child did not start"
        st2 = status("probe")
        assert st2.running and st2.pid == st.pid
        stopped = stop("probe")
        assert not stopped.running
        st3 = status("probe")
        assert not st3.running
    print("WHISP-579 DAEMON PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
