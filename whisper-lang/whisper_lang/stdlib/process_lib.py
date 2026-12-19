"""WHISP-304: std.process — safe command runner with timeouts.

Runs external commands WITHOUT a shell (argv lists only; shell strings
are refused), captures stdout/stderr/exit code, enforces timeouts, and
reports every outcome as a :class:`Completed` value (or a
:class:`ProcessError` when ``report_errors=False`` / ``check=True``):
launch failures (missing executable, permission), timeouts (with
whatever partial output was captured), and nonzero exits are all
first-class results, never tracebacks. Optional ``env`` entries merge
over the parent environment; ``input_text`` is piped to stdin.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
from dataclasses import dataclass


class ProcessError(RuntimeError):
    pass


@dataclass(frozen=True)
class Completed:
    argv: tuple
    exit_code: int | None      # None when the process never exited (timeout/launch)
    stdout: str
    stderr: str
    timed_out: bool
    duration: float            # seconds, wall clock
    launch_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.launch_error is None

    def require_ok(self) -> "Completed":
        if not self.ok:
            detail = self.launch_error or (
                "timed out" if self.timed_out else f"exited {self.exit_code}")
            raise ProcessError(
                f"{list(self.argv)!r} {detail}"
                + (f"\nstderr: {self.stderr.strip()}" if self.stderr.strip() else ""))
        return self


def _validate_argv(argv) -> tuple:
    if isinstance(argv, (str, bytes)):
        raise ProcessError(
            "argv must be a list of arguments, not a shell string "
            "(std.process never invokes a shell)")
    parts = tuple(argv)
    if not parts:
        raise ProcessError("argv must not be empty")
    if any(not isinstance(p, str) or p == "" for p in parts):
        raise ProcessError(f"every argv element must be a non-empty string: {parts!r}")
    return parts


def run(argv, timeout: float | None = None, cwd: str | None = None,
        env: dict | None = None, input_text: str | None = None,
        report_errors: bool = True) -> Completed:
    """Run ``argv`` capturing output. ``report_errors=False`` raises instead
    of returning a Completed for launch failures/timeouts/nonzero exits."""
    parts = _validate_argv(argv)
    if timeout is not None and timeout <= 0:
        raise ProcessError(f"timeout must be positive, got {timeout!r}")
    merged_env = None
    if env is not None:
        merged_env = {**os.environ, **{str(k): str(v) for k, v in env.items()}}
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            list(parts), capture_output=True, text=True, timeout=timeout,
            cwd=cwd, env=merged_env, shell=False,
            input=input_text, stdin=None if input_text is not None else subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        result = Completed(parts, None,
                           exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or ""),
                           exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or ""),
                           True, time.perf_counter() - start)
        if not report_errors:
            result.require_ok()
        return result
    except OSError as exc:  # missing executable, permission denied, bad cwd
        result = Completed(parts, None, "", "", False,
                           time.perf_counter() - start, launch_error=str(exc))
        if not report_errors:
            result.require_ok()
        return result
    result = Completed(parts, proc.returncode, proc.stdout, proc.stderr,
                       False, time.perf_counter() - start)
    if not report_errors:
        result.require_ok()
    return result


def checked(argv, **kwargs) -> Completed:
    """Run and raise ProcessError on any failure (nonzero/timeout/launch)."""
    return run(argv, report_errors=False, **kwargs)


def which(program: str) -> str | None:
    return shutil.which(program)


def exit_code_or(argv, default: int = 127, **kwargs) -> int:
    """Exit code of a run, or ``default`` if it could not be launched."""
    result = run(argv, **kwargs)
    return default if result.exit_code is None else result.exit_code
