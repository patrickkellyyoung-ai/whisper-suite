"""Strict CLI flags and argv-only subprocess capture, usable without an IDE."""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import argparse
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.runtime.env import RuntimeEnvironment, RuntimeEnvironmentError


class OSLibError(ValueError):
    pass


class FlagParseError(OSLibError):
    pass


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError("float flags must be finite")
    return value


@dataclass(frozen=True)
class Flag:
    name: str
    kind: str = "str"
    short: str | None = None
    default: str | int | float | bool | None = None
    required: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", self.name):
            raise FlagParseError("flag name must be an identifier without leading dashes")
        if self.name == "_positionals":
            raise FlagParseError("reserved flag name")
        if self.kind not in ("str", "int", "float", "bool"):
            raise FlagParseError(f"unsupported flag kind: {self.kind}")
        if self.short is not None and (not isinstance(self.short, str) or not re.fullmatch(r"[a-zA-Z]", self.short)):
            raise FlagParseError("short flag must be one ASCII letter")
        if type(self.required) is not bool:
            raise FlagParseError("required must be boolean")
        if self.default is not None:
            expected = {"str": str, "int": int, "float": (int, float), "bool": bool}[self.kind]
            if not isinstance(self.default, expected) or (self.kind in ("int", "float") and isinstance(self.default, bool)):
                raise FlagParseError(f"default must match {self.kind} flag type")
            if self.kind == "float" and not math.isfinite(self.default):
                raise FlagParseError("float default must be finite")


@dataclass(frozen=True)
class ParsedFlags:
    values: dict[str, str | int | float | bool | None]
    positionals: tuple[str, ...]


class _FlagParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise FlagParseError(message)


def parse_flags(argv: Sequence[str], flags: Sequence[Flag]) -> ParsedFlags:
    if not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)):
        raise FlagParseError("argv must be an explicit sequence of argument strings")
    try:
        args = RuntimeEnvironment.from_process(argv, environ={}).argv
    except RuntimeEnvironmentError as exc:
        raise FlagParseError(str(exc)) from exc
    if (not isinstance(flags, Sequence) or isinstance(flags, (str, bytes))
            or any(not isinstance(flag, Flag) for flag in flags)):
        raise FlagParseError("flag schema must contain Flag definitions")
    parser = _FlagParser(add_help=False, allow_abbrev=False)
    aliases = set()
    for flag in flags:
        options = ["--" + flag.name] + (["-" + flag.short] if flag.short else [])
        generated = options + (["--no-" + flag.name] if flag.kind == "bool" else [])
        if any(option in aliases for option in generated):
            raise FlagParseError(f"duplicate flag alias for {flag.name}")
        aliases.update(generated)
        if flag.kind == "bool":
            parser.add_argument(*options, dest=flag.name, action=argparse.BooleanOptionalAction,
                                default=False if flag.default is None else flag.default, required=flag.required)
        else:
            converter = {"str": str, "int": int, "float": _finite_float}[flag.kind]
            parser.add_argument(*options, dest=flag.name, type=converter,
                                default=flag.default, required=flag.required)
    parser.add_argument("_positionals", nargs="*")
    values = vars(parser.parse_args(list(args)))
    return ParsedFlags(values, tuple(values.pop("_positionals")))


@dataclass(frozen=True)
class ProcessResult:
    argv: tuple[str, ...]
    exit_code: int
    stdout: bytes
    stderr: bytes
    duration_ms: float

    @property
    def ok(self) -> bool:
        return self.exit_code == 0

    def stdout_text(self, encoding: str = "utf-8") -> str:
        return self.stdout.decode(encoding)

    def stderr_text(self, encoding: str = "utf-8") -> str:
        return self.stderr.decode(encoding)


class ProcessFailed(OSLibError):
    def __init__(self, result: ProcessResult):
        self.result = result
        super().__init__(f"process exited with code {result.exit_code}: {result.argv[0]}")


class ProcessTimeout(OSLibError):
    def __init__(self, argv: tuple[str, ...], timeout_s: float, stdout: bytes, stderr: bytes):
        self.argv, self.timeout_s, self.stdout, self.stderr = argv, timeout_s, stdout, stderr
        super().__init__(f"process timed out after {timeout_s} seconds: {argv[0]}")


def run_capture(
    argv: Sequence[str], *, cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None, input: bytes | None = None,
    timeout_s: float = 30.0, check: bool = False,
) -> ProcessResult:
    """Capture exact bytes with no shell. Timeout kills/reaps the direct child.

    Environment entries override the inherited environment. Capture is buffered;
    this is not a fixed-memory output limiter or a descendant process sandbox.
    """
    if not isinstance(argv, Sequence) or isinstance(argv, (str, bytes)):
        raise OSLibError("argv must be an explicit sequence of argument strings")
    try:
        args = RuntimeEnvironment.from_process(argv, environ={}).argv
    except RuntimeEnvironmentError as exc:
        raise OSLibError(str(exc)) from exc
    if not args or not args[0].strip():
        raise OSLibError("subprocess argv requires a non-empty executable")
    if os.name == "nt" and Path(args[0]).suffix.lower() in (".bat", ".cmd"):
        raise OSLibError("batch scripts are not supported by argv-only execution")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise OSLibError("timeout_s must be finite and positive")
    if type(check) is not bool:
        raise OSLibError("check must be boolean")
    if input is not None and not isinstance(input, bytes):
        raise OSLibError("subprocess input must be bytes")
    environment = None
    if env is not None:
        try:
            validated = RuntimeEnvironment.from_process([], environ=env).environ
        except RuntimeEnvironmentError as exc:
            raise OSLibError(str(exc)) from exc
        environment = {**os.environ, **validated}
    started = time.perf_counter()
    try:
        completed = subprocess.run(args, cwd=cwd, env=environment, input=input,
                                   stdin=subprocess.DEVNULL if input is None else None,
                                   capture_output=True, timeout=timeout_s, shell=False)
    except subprocess.TimeoutExpired as exc:
        raise ProcessTimeout(args, timeout_s, exc.stdout or b"", exc.stderr or b"") from exc
    except OSError as exc:
        raise OSLibError(f"failed to launch {args[0]}: {exc}") from exc
    result = ProcessResult(args, completed.returncode, completed.stdout, completed.stderr,
                           (time.perf_counter() - started) * 1000)
    if check and not result.ok:
        raise ProcessFailed(result)
    return result


EXPORTS = {"Flag": Flag, "parse_flags": parse_flags, "run_capture": run_capture}


def main() -> int:
    import pytest

    code = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" /
                           "test_whisp_095_os_lib.py"), "-q", "-s"])
    if code == 0:
        print("WHISP-095 PASS: strict CLI flags, real argv-only subprocess capture and .wh interop")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
