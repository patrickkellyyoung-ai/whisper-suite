"""Execution timeout & output limiter (APEX-034).

``run_limited`` runs one command under hard resource limits:

* a **wall-clock timeout** - on expiry the whole process TREE is terminated (grace period, then kill), so a shell
  that spawned a runaway child cannot leave it behind;
* **stdout / stderr byte caps** - at most ``max_stdout_bytes`` / ``max_stderr_bytes`` are kept; the excess is counted
  (``*_dropped``) and either discarded while the pipe is still drained (so the child never blocks on a full pipe) or,
  with ``kill_on_output_limit=True`` (default), the command is killed as soon as a cap is exceeded - the right
  behaviour for a runaway printer.

The returned ``ExecResult`` says exactly what happened (``finish_reason`` is ``exit``, ``timeout`` or
``output_limit``) and never raises for a command that merely fails or is stopped.  Invalid limits and commands that
cannot be started raise ``ApexError``.  ``ExecResult.to_tool_result`` converts to the shared ``ToolResult`` contract.
"""
from __future__ import annotations

import codecs
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union

from apex.contracts import ApexError, ToolResult

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_STREAM_BYTES = 1_000_000
_CHUNK = 65536
_IS_WINDOWS = os.name == "nt"

Command = Union[str, Sequence[str]]


@dataclass(frozen=True)
class ExecLimits:
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_stdout_bytes: int = DEFAULT_MAX_STREAM_BYTES
    max_stderr_bytes: int = DEFAULT_MAX_STREAM_BYTES
    kill_on_output_limit: bool = True
    grace_s: float = 1.0          # terminate -> wait this long -> kill

    def __post_init__(self) -> None:
        def bad(field: str, why: str) -> ApexError:
            return ApexError("EXEC_LIMITS_INVALID", f"{field}: {why}")
        if isinstance(self.timeout_s, bool) or not isinstance(self.timeout_s, (int, float)) \
                or not (0 < self.timeout_s < float("inf")):
            raise bad("timeout_s", f"must be a finite number > 0, got {self.timeout_s!r}")
        for name in ("max_stdout_bytes", "max_stderr_bytes"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise bad(name, f"must be an int >= 0, got {v!r}")
        if isinstance(self.grace_s, bool) or not isinstance(self.grace_s, (int, float)) or self.grace_s < 0:
            raise bad("grace_s", f"must be a number >= 0, got {self.grace_s!r}")
        if not isinstance(self.kill_on_output_limit, bool):
            raise bad("kill_on_output_limit", "must be a bool")


@dataclass
class ExecResult:
    command: str
    pid: Optional[int]
    returncode: Optional[int]
    stdout: str
    stderr: str
    stdout_bytes: int            # bytes kept
    stderr_bytes: int
    stdout_dropped: int          # bytes read but not kept
    stderr_dropped: int
    finish_reason: str           # "exit" | "timeout" | "output_limit"
    duration_s: float
    killed: bool

    @property
    def timed_out(self) -> bool:
        return self.finish_reason == "timeout"

    @property
    def output_limited(self) -> bool:
        return self.finish_reason == "output_limit"

    @property
    def stdout_truncated(self) -> bool:
        return self.stdout_dropped > 0

    @property
    def stderr_truncated(self) -> bool:
        return self.stderr_dropped > 0

    @property
    def ok(self) -> bool:
        return self.finish_reason == "exit" and self.returncode == 0

    def render(self) -> str:
        """stdout (+ stderr) with explicit truncation / termination markers."""
        parts = [self.stdout]
        if self.stdout_truncated:
            parts.append(f"\n[... stdout truncated: {self.stdout_dropped} more bytes dropped ...]")
        if self.stderr:
            parts.append("\n[stderr]\n" + self.stderr)
        if self.stderr_truncated:
            parts.append(f"\n[... stderr truncated: {self.stderr_dropped} more bytes dropped ...]")
        if self.timed_out:
            parts.append(f"\n[command terminated after {self.duration_s:.1f}s: wall-clock timeout]")
        elif self.output_limited:
            parts.append("\n[command terminated: output limit exceeded]")
        return "".join(parts)

    def to_tool_result(self, tool_call_id: str, name: str = "terminal") -> ToolResult:
        err = None
        if self.timed_out:
            err = "timeout"
        elif self.output_limited:
            err = "output_limit"
        elif self.returncode not in (0, None):
            err = f"exit code {self.returncode}"
        return ToolResult(tool_call_id=tool_call_id, name=name, ok=self.ok, output=self.render(), error=err,
                          duration_ms=self.duration_s * 1000.0,
                          metadata={"returncode": self.returncode, "finish_reason": self.finish_reason,
                                    "stdout_dropped": self.stdout_dropped, "stderr_dropped": self.stderr_dropped,
                                    "killed": self.killed, "pid": self.pid})


class _Capture(threading.Thread):
    """Drains one pipe to EOF, keeping at most ``cap`` bytes and counting the rest."""

    def __init__(self, pipe, cap: int, on_overflow) -> None:
        super().__init__(daemon=True)
        self.pipe, self.cap, self.on_overflow = pipe, cap, on_overflow
        self.buf = bytearray()
        self.dropped = 0

    def run(self) -> None:
        try:
            while True:
                chunk = self.pipe.read1(_CHUNK) if hasattr(self.pipe, "read1") else self.pipe.read(_CHUNK)
                if not chunk:
                    break
                room = self.cap - len(self.buf)
                if room > 0:
                    self.buf += chunk[:room]
                over = len(chunk) - max(room, 0)
                if over > 0:
                    self.dropped += over
                    self.on_overflow()
        except (OSError, ValueError):
            pass  # pipe closed under us after the process was killed


def _decode(buf: bytearray) -> str:
    # An incremental decoder with final=False silently holds back a trailing, cut-off multi-byte sequence (the cap
    # may have split a character) instead of emitting U+FFFD for it; genuinely invalid bytes still become U+FFFD.
    return codecs.getincrementaldecoder("utf-8")(errors="replace").decode(bytes(buf), final=False)


def kill_process_tree(proc: subprocess.Popen, grace_s: float = 1.0) -> bool:
    """Terminate ``proc`` and every descendant; escalate to kill after ``grace_s``. Returns True if it was alive."""
    if proc.poll() is not None and not _descendants(proc.pid):
        return False
    try:
        import psutil  # type: ignore
        try:
            root = psutil.Process(proc.pid)
            victims = root.children(recursive=True) + [root]
        except psutil.NoSuchProcess:
            return False
        for p in victims:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _gone, alive = psutil.wait_procs(victims, timeout=grace_s)
        for p in alive:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive, timeout=5)
        return True
    except ImportError:
        pass
    if _IS_WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(min(grace_s, 0.5))
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    return True


def _descendants(pid: int) -> list:
    try:
        import psutil  # type: ignore
        return psutil.Process(pid).children(recursive=True)
    except Exception:
        return []


def run_limited(command: Command, *, limits: Optional[ExecLimits] = None, cwd: Optional[str] = None,
                env: Optional[Mapping[str, str]] = None, stdin_text: Optional[str] = None,
                shell: Optional[bool] = None) -> ExecResult:
    """Run ``command`` (argv list, or a string run through the shell) under ``limits``."""
    limits = limits or ExecLimits()
    if isinstance(command, str):
        if not command.strip():
            raise ApexError("EXEC_EMPTY_COMMAND", "command is empty")
        use_shell = True if shell is None else shell
        shown = command
    else:
        argv = [str(a) for a in command]
        if not argv or not argv[0]:
            raise ApexError("EXEC_EMPTY_COMMAND", "command is empty")
        use_shell = bool(shell)
        shown = " ".join(shlex.quote(a) for a in argv) if not _IS_WINDOWS else subprocess.list2cmdline(argv)
        if use_shell:
            command = shown
    popen_kw: dict = dict(stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
                          env=dict(env) if env is not None else None, shell=use_shell)
    if _IS_WINDOWS:
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:
        popen_kw["start_new_session"] = True
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(command, **popen_kw)
    except (OSError, ValueError) as exc:
        raise ApexError("EXEC_START_FAILED", f"could not start {shown!r}: {exc}", cause=type(exc).__name__) from exc

    overflow = threading.Event()
    kill_lock = threading.Lock()
    state = {"reason": None, "killed": False}

    def stop(reason: str) -> None:
        with kill_lock:
            if state["reason"] is None:
                state["reason"] = reason
                state["killed"] = kill_process_tree(proc, limits.grace_s)

    def on_overflow() -> None:
        overflow.set()

    out_t = _Capture(proc.stdout, limits.max_stdout_bytes, on_overflow)
    err_t = _Capture(proc.stderr, limits.max_stderr_bytes, on_overflow)
    out_t.start(); err_t.start()
    if stdin_text is not None:
        try:
            proc.stdin.write(stdin_text.encode("utf-8")); proc.stdin.close()
        except (BrokenPipeError, OSError):
            pass

    deadline = t0 + limits.timeout_s
    while proc.poll() is None:
        if limits.kill_on_output_limit and overflow.is_set():
            stop("output_limit")
            break
        if time.monotonic() >= deadline:
            stop("timeout")
            break
        time.sleep(0.01)
    try:
        proc.wait(timeout=limits.grace_s + 6)
    except subprocess.TimeoutExpired:  # pragma: no cover - kill failed; escalate once more
        proc.kill()
        proc.wait(timeout=5)
    out_t.join(timeout=5); err_t.join(timeout=5)
    for pipe in (proc.stdout, proc.stderr):
        try:
            pipe.close()
        except OSError:
            pass
    reason = state["reason"] or "exit"
    return ExecResult(command=shown, pid=proc.pid, returncode=proc.returncode,
                      stdout=_decode(out_t.buf), stderr=_decode(err_t.buf),
                      stdout_bytes=len(out_t.buf), stderr_bytes=len(err_t.buf),
                      stdout_dropped=out_t.dropped, stderr_dropped=err_t.dropped,
                      finish_reason=reason, duration_s=time.monotonic() - t0, killed=bool(state["killed"]))


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Run a command under timeout and output limits")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_STREAM_BYTES)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    cmd = [c for c in a.cmd if c != "--"]
    if not cmd:
        ap.error("no command given")
    r = run_limited(cmd, limits=ExecLimits(a.timeout, a.max_bytes, a.max_bytes))
    print(r.render())
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
