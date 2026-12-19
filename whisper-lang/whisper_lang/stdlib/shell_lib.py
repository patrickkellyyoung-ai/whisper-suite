"""Allowlisted, bounded external-command execution for Whisper (WHISP-574).

The PowerShell, Bash, and CMD dialects are accepted as quoting formats only:
commands are tokenized into argv and launched directly with ``shell=False``.
Pipes, redirection, expansion, command separators, and script evaluation are
intentionally unsupported. Each executable must have an exact argument vector
in :class:`ShellPolicy`; this keeps permission decisions reviewable.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import os
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

__all__ = [
    "ShellError", "CommandDenied", "ShellPolicy", "ShellResult",
    "parse_command", "run", "run_command",
]

_DIALECTS = {"bash", "sh", "posix", "powershell", "pwsh", "cmd", "cmd.exe"}
_SHELL_METACHARS = frozenset(";&|<>`$\n\r")
DEFAULT_TIMEOUT = 10.0
MAX_TIMEOUT = 120.0
DEFAULT_OUTPUT_LIMIT = 256 * 1024
MAX_OUTPUT_LIMIT = 2 * 1024 * 1024


class ShellError(ValueError):
    """Invalid command, policy, or execution configuration."""


class CommandDenied(ShellError):
    """The executable, arguments, cwd, or environment is not allowlisted."""


@dataclass(frozen=True)
class ShellPolicy:
    """Explicitly permit executable names and exact argument vectors.

    ``commands`` maps an executable name or absolute path to the complete
    argument vectors allowed for that executable. A rule with no vectors
    permits only the no-argument invocation. For example::

        ShellPolicy(commands={sys.executable: [("-c", "print('hello')")]})

    Optional cwd roots restrict working directories. Supplied environment
    keys must be listed in ``allowed_environment``; PATH and shell-control
    variables can never be overridden.
    """

    commands: Mapping[str, Sequence[Sequence[str]]] = field(default_factory=dict)
    cwd_roots: Sequence[str | os.PathLike] = ()
    allowed_environment: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        normalized: dict[str, tuple[tuple[str, ...], ...]] = {}
        for executable, vectors in self.commands.items():
            if not isinstance(executable, str) or not executable.strip():
                raise ShellError("allowlisted executable names must be non-empty strings")
            key = _command_key(executable)
            if key in normalized:
                raise ShellError(f"duplicate executable allowlist entry: {executable!r}")
            args = tuple(tuple(_validate_arg(arg) for arg in vector) for vector in vectors)
            if len(set(args)) != len(args):
                raise ShellError(f"duplicate allowed argument vector for {executable!r}")
            normalized[key] = args
        object.__setattr__(self, "commands", normalized)
        roots = tuple(Path(root).expanduser().resolve() for root in self.cwd_roots)
        object.__setattr__(self, "cwd_roots", roots)
        env_keys = frozenset(str(key) for key in self.allowed_environment)
        forbidden = {"PATH", "PATHEXT", "COMSPEC", "SHELL", "BASH_ENV", "ENV"}
        if any(key.upper() in forbidden for key in env_keys):
            raise ShellError("PATH and shell-control environment variables cannot be allowlisted")
        object.__setattr__(self, "allowed_environment", env_keys)


@dataclass(frozen=True)
class ShellResult:
    """Captured result from one direct child process."""

    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration: float
    timed_out: bool = False
    output_truncated: bool = False

    @property
    def ok(self) -> bool:
        """Whether the child exited successfully before its deadline."""
        return self.returncode == 0 and not self.timed_out


def parse_command(command: str, dialect: str = "bash") -> list[str]:
    """Split one simple command line without expanding or running a shell.

    The Windows dialects accept simple single/double quoted arguments using
    ``shlex``'s non-POSIX tokenizer. Bash uses POSIX quoting. Shell syntax
    metacharacters are rejected before tokenization; pass an argv sequence to
    :func:`run_command` when an argument legitimately contains one.
    """
    kind = _normalize_dialect(dialect)
    if not isinstance(command, str) or not command.strip():
        raise ShellError("command line must be a non-empty string")
    if any(char in command for char in _SHELL_METACHARS):
        raise CommandDenied("shell operators, expansion, and line breaks are not permitted")
    try:
        parts = shlex.split(command, posix=(kind == "bash"))
    except ValueError as exc:
        raise ShellError(f"invalid command quoting: {exc}") from exc
    if kind != "bash":
        parts = [part[1:-1] if len(part) >= 2 and part[0] == part[-1] and part[0] in "\"'" else part
                 for part in parts]
    if not parts:
        raise ShellError("command line contains no executable")
    return [_validate_arg(part) for part in parts]


def run_command(
    command: str | Sequence[str],
    *,
    policy: ShellPolicy,
    dialect: str = "bash",
    cwd: str | os.PathLike | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float = DEFAULT_TIMEOUT,
    output_limit: int = DEFAULT_OUTPUT_LIMIT,
) -> ShellResult:
    """Run one exactly allowlisted command without a shell process.

    Output is drained concurrently and retained only up to ``output_limit``
    bytes per stream, preventing a noisy child from growing memory without
    bound. On timeout, the child is terminated and captured output is returned.
    """
    if not isinstance(policy, ShellPolicy):
        raise ShellError("policy must be a ShellPolicy")
    kind = _normalize_dialect(dialect)
    argv = parse_command(command, dialect=kind) if isinstance(command, str) else _validate_argv(command)
    executable, rule_args = _resolve_rule(argv[0], policy)
    args = tuple(argv[1:])
    if args not in rule_args:
        raise CommandDenied(f"arguments are not allowlisted for {Path(argv[0]).name!r}")
    working_dir = _validate_cwd(cwd, policy)
    child_env = _validate_environment(env, policy)
    seconds = _bounded_number(timeout, "timeout", 0.01, MAX_TIMEOUT)
    limit = _bounded_integer(output_limit, "output_limit", 1, MAX_OUTPUT_LIMIT)
    child_argv = (executable, *args)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            child_argv,
            cwd=str(working_dir) if working_dir else None,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            close_fds=True,
        )
    except OSError as exc:
        raise ShellError(f"could not start allowlisted command: {exc}") from exc

    stdout = bytearray()
    stderr = bytearray()
    truncated = [False, False]
    readers = [
        threading.Thread(target=_drain, args=(process.stdout, stdout, limit, truncated, 0), daemon=True),
        threading.Thread(target=_drain, args=(process.stderr, stderr, limit, truncated, 1), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timed_out = False
    try:
        process.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        process.kill()
        process.wait()
    for reader in readers:
        reader.join(timeout=5)
    if any(reader.is_alive() for reader in readers):
        raise ShellError("output reader did not stop after child termination")
    return ShellResult(
        argv=tuple(child_argv),
        returncode=int(process.returncode if process.returncode is not None else -1),
        stdout=bytes(stdout).decode("utf-8", errors="replace"),
        stderr=bytes(stderr).decode("utf-8", errors="replace"),
        duration=max(0.0, time.monotonic() - started),
        timed_out=timed_out,
        output_truncated=any(truncated),
    )


def run(command: str | Sequence[str], **options) -> ShellResult:
    """Convenience alias for :func:`run_command`."""
    return run_command(command, **options)


def _drain(stream, target: bytearray, limit: int, truncated: list[bool], index: int) -> None:
    try:
        while True:
            chunk = stream.read(8192)
            if not chunk:
                return
            remaining = limit - len(target)
            if remaining > 0:
                target.extend(chunk[:remaining])
            if len(chunk) > max(remaining, 0):
                truncated[index] = True
    finally:
        stream.close()


def _validate_argv(command: Sequence[str]) -> list[str]:
    if isinstance(command, (bytes, bytearray)) or not isinstance(command, Sequence):
        raise ShellError("command must be a string or argv sequence")
    argv = [_validate_arg(arg) for arg in command]
    if not argv:
        raise ShellError("argv must include an executable")
    return argv


def _validate_arg(value: str) -> str:
    if not isinstance(value, str) or "\x00" in value or "\n" in value or "\r" in value:
        raise ShellError("command arguments must be strings without NUL or line breaks")
    return value


def _normalize_dialect(value: str) -> str:
    key = str(value).strip().lower()
    if key not in _DIALECTS:
        raise ShellError(f"unsupported shell dialect {value!r}; use bash, powershell, or cmd")
    return "bash" if key in {"bash", "sh", "posix"} else ("cmd" if key == "cmd.exe" else key)


def _command_key(executable: str) -> str:
    value = executable.strip()
    return os.path.normcase(os.path.normpath(value)).casefold()


def _resolve_rule(requested: str, policy: ShellPolicy) -> tuple[str, tuple[tuple[str, ...], ...]]:
    token = Path(requested).expanduser()
    absolute_request = token.is_absolute() or bool(token.parent != Path("."))
    request_key = _command_key(str(token.resolve())) if absolute_request else _command_key(token.name)
    for allowed, vectors in policy.commands.items():
        allowed_path = Path(allowed)
        is_path_rule = allowed_path.is_absolute() or bool(allowed_path.parent != Path("."))
        if is_path_rule:
            resolved_rule = str(allowed_path.expanduser().resolve())
            if absolute_request and os.path.normcase(resolved_rule).casefold() == request_key:
                return resolved_rule, vectors
            continue
        allowed_name = allowed_path.name.casefold()
        if absolute_request:
            if token.name.casefold() not in {allowed_name, allowed_name + ".exe"}:
                continue
        elif request_key not in {allowed, allowed_name, allowed_name + ".exe"}:
            continue
        resolved = shutil.which(allowed)
        if resolved:
            return str(Path(resolved).resolve()), vectors
        if os.path.isfile(allowed):
            return str(Path(allowed).resolve()), vectors
    raise CommandDenied(f"executable {Path(requested).name!r} is not allowlisted or unavailable")


def _validate_cwd(cwd, policy: ShellPolicy) -> Path | None:
    if cwd is None:
        return None
    path = Path(cwd).expanduser().resolve()
    if not path.is_dir():
        raise ShellError(f"working directory does not exist: {path}")
    if policy.cwd_roots and not any(path == root or root in path.parents for root in policy.cwd_roots):
        raise CommandDenied(f"working directory is outside allowed roots: {path}")
    return path


def _validate_environment(env, policy: ShellPolicy) -> dict[str, str] | None:
    if env is None:
        return None
    if not isinstance(env, Mapping):
        raise ShellError("env must be a mapping of explicitly allowed variables")
    values: dict[str, str] = {}
    for key, value in env.items():
        name = str(key)
        if name not in policy.allowed_environment:
            raise CommandDenied(f"environment variable {name!r} is not allowlisted")
        if name.upper() in {"PATH", "PATHEXT", "COMSPEC", "SHELL", "BASH_ENV", "ENV"}:
            raise CommandDenied(f"environment variable {name!r} cannot be overridden")
        if not isinstance(value, str) or "\x00" in value:
            raise ShellError(f"environment value for {name!r} must be a NUL-free string")
        values[name] = value
    merged = os.environ.copy()
    merged.update(values)
    return merged


def _bounded_number(value, label: str, minimum: float, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ShellError(f"{label} must be a number")
    number = float(value)
    if not minimum <= number <= maximum:
        raise ShellError(f"{label} must be between {minimum:g} and {maximum:g}")
    return number


def _bounded_integer(value, label: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ShellError(f"{label} must be an integer between {minimum} and {maximum}")
    return value


def main() -> int:
    """Execute a real allowlisted self-check using the active Python runtime."""
    import sys

    policy = ShellPolicy(commands={sys.executable: [("-c", "print('WHISP_574_SHELL_LIB_PASS')")]})
    result = run_command([sys.executable, "-c", "print('WHISP_574_SHELL_LIB_PASS')"], policy=policy)
    if not result.ok or result.stdout.strip() != "WHISP_574_SHELL_LIB_PASS":
        print("shell runner self-check failed")
        return 1
    print("WHISP_574_SHELL_LIB_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
