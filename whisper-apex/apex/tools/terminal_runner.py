"""APEX-031: controlled terminal runner.

Executes approved shell commands inside a designated workspace and returns
stdout, stderr, exit code, and duration. Safety is layered:

* Every command is classified by ``apex.tools.cmd_policy`` first; blocked
  decisions raise ``CommandBlocked`` before anything runs.
* Tokenized execution (no shell interpolation): strings are split with
  ``shlex`` and run as argv lists, so metacharacters are inert data.
* cwd is jailed to the workspace (``cwd`` must resolve inside it).
* Hard timeout (``TerminalTimeout`` with partial output), stdin DEVNULL
  (interactive commands fail fast instead of hanging), and output caps
  with explicit truncation flags.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from apex.contracts import ApexError, RiskLevel
from apex.tools.cmd_policy import CommandBlocked, classify

if TYPE_CHECKING:
    from apex.tools.terminal_audit import TerminalAudit


class TerminalTimeout(ApexError):
    def __init__(self, command: str, timeout_s: float, stdout: str = "", stderr: str = ""):
        super().__init__(code="TERMINAL_TIMEOUT",
                         message=f"command timed out after {timeout_s}s: {command}",
                         recoverable=True, cause=f"stdout_tail={stdout[-200:]!r}")
        self.command, self.timeout_s = command, timeout_s
        self.stdout, self.stderr = stdout, stderr


class WorkspaceEscapeError(ApexError):
    def __init__(self, cwd: str, workspace: str):
        super().__init__(code="WORKSPACE_ESCAPE",
                         message=f"cwd {cwd!r} escapes workspace {workspace!r}")
        self.recoverable = False


@dataclass
class CommandResult:
    command: str
    exit_code: int
    stdout: str
    stderr: str
    duration_ms: float
    risk: RiskLevel
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.exit_code == 0

    def to_dict(self) -> dict:
        return {**self.__dict__, "ok": self.ok, "risk": self.risk.value}


class ControlledTerminalRunner:
    def __init__(self, workspace: str | Path, *, allow_destructive: bool = False,
                 allow_network: bool = False, default_timeout: float = 60.0,
                 max_output_bytes: int = 1_000_000, extra_env: dict[str, str] | None = None,
                 audit: TerminalAudit | None = None):
        self.workspace = Path(workspace).resolve()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.allow_destructive = allow_destructive
        self.allow_network = allow_network
        self.default_timeout = default_timeout
        self.max_output_bytes = int(max_output_bytes)
        self.extra_env = dict(extra_env or {})
        self.audit = audit

    def _resolve_cwd(self, cwd: str | Path) -> Path:
        p = Path(cwd)
        if not p.is_absolute():
            p = self.workspace / p
        resolved = p.resolve()
        if not resolved.is_relative_to(self.workspace):
            raise WorkspaceEscapeError(str(cwd), str(self.workspace))
        return resolved

    @staticmethod
    def _tokenize(command: str | list[str]) -> tuple[list[str], str]:
        if isinstance(command, str):
            if not command.strip():
                raise ValueError("command is empty")
            try:
                argv = shlex.split(command)
            except ValueError as exc:
                raise ValueError(f"command could not be parsed: {exc}") from exc
            return argv, command.strip()
        argv = [str(a) for a in command]
        if not argv:
            raise ValueError("command is empty")
        return argv, " ".join(argv)

    def _cap(self, text: str) -> tuple[str, bool]:
        data = text.encode("utf-8", errors="replace")
        if len(data) <= self.max_output_bytes:
            return text, False
        return data[: self.max_output_bytes].decode("utf-8", errors="replace"), True

    def run(self, command: str | list[str], *, cwd: str | Path = ".",
            timeout: float | None = None, extra_env: dict[str, str] | None = None,
            task_id: str = "", approval_id: str | None = None) -> CommandResult:
        argv, display = self._tokenize(command)
        decision = classify(display, allow_network=self.allow_network,
                            allow_destructive=self.allow_destructive)
        if not decision.allowed:
            raise CommandBlocked(decision)
        workdir = self._resolve_cwd(cwd)
        if self.audit is not None:
            self.audit.validate_context(task_id, workdir, approval_id)
        env = dict(os.environ)
        env.update(self.extra_env)
        env.update(extra_env or {})
        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(argv, cwd=str(workdir), capture_output=True, text=True,
                                  timeout=effective_timeout, stdin=subprocess.DEVNULL, env=env)
        except subprocess.TimeoutExpired as exc:
            duration = (time.perf_counter() - t0) * 1000.0
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            if self.audit is not None:
                self.audit.record(task_id, command=display, argv=argv, workspace=workdir,
                                  approval_id=approval_id, exit_code=None, stdout=out, stderr=err,
                                  duration_ms=duration, timed_out=True)
            raise TerminalTimeout(display, effective_timeout, out, err) from exc
        except OSError as exc:
            if self.audit is not None:
                self.audit.record(task_id, command=display, argv=argv, workspace=workdir,
                                  approval_id=approval_id, exit_code=None, stdout="", stderr="",
                                  duration_ms=(time.perf_counter() - t0) * 1000,
                                  error=f"{type(exc).__name__}: {exc}")
            raise
        duration = (time.perf_counter() - t0) * 1000.0
        stdout, s_trunc = self._cap(proc.stdout or "")
        stderr, e_trunc = self._cap(proc.stderr or "")
        result = CommandResult(command=display, exit_code=int(proc.returncode),
                               stdout=stdout, stderr=stderr, duration_ms=duration,
                               risk=decision.risk, stdout_truncated=s_trunc,
                               stderr_truncated=e_trunc)
        if self.audit is not None:
            self.audit.record(task_id, command=display, argv=argv, workspace=workdir,
                              approval_id=approval_id, exit_code=result.exit_code,
                              stdout=proc.stdout, stderr=proc.stderr, duration_ms=duration)
        return result

    def python(self, code: str, *, cwd: str | Path = ".", timeout: float | None = None) -> CommandResult:
        """Run a snippet with the current interpreter (no shell involved)."""
        return self.run([sys.executable, "-c", code], cwd=cwd, timeout=timeout)
