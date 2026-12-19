"""Execute compiled JavaScript with real Node.js/Bun processes and bounded capture."""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

__all__ = ["JSResult", "JSRunnerError", "run_file", "run_source"]


class JSRunnerError(RuntimeError):
    def __init__(self, code: str, message: str, *, stdout_bytes: bytes = b"",
                 stderr_bytes: bytes = b""):
        self.code = code
        self.stdout_bytes, self.stderr_bytes = stdout_bytes, stderr_bytes
        super().__init__(message)


@dataclass(frozen=True)
class JSResult:
    runtime: str
    command: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_s: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0

    def require_success(self) -> JSResult:
        if not self.ok:
            raise JSRunnerError("NONZERO_EXIT", f"{self.runtime} exited with code {self.returncode}",
                                stdout_bytes=self.stdout.encode("utf-8"),
                                stderr_bytes=self.stderr.encode("utf-8"))
        return self


def _runtime(name: str) -> tuple[str, str]:
    if name not in ("node", "bun", "auto"):
        raise JSRunnerError("INVALID_INPUT", "runtime must be node, bun or auto")
    for candidate in (("node", "bun") if name == "auto" else (name,)):
        executable = shutil.which(candidate)
        if executable:
            return candidate, executable
    raise JSRunnerError("RUNTIME_NOT_FOUND", f"{name} unavailable on PATH; install Node.js or Bun")


def _limits(timeout_s: float, max_output_bytes: int) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise JSRunnerError("INVALID_INPUT", "timeout_s must be a positive finite number")
    try:
        timeout = float(timeout_s)
    except OverflowError as error:
        raise JSRunnerError("INVALID_INPUT", "timeout_s must be finite") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise JSRunnerError("INVALID_INPUT", "timeout_s must be a positive finite number")
    if type(max_output_bytes) is not int or max_output_bytes < 1:
        raise JSRunnerError("INVALID_INPUT", "max_output_bytes must be a positive integer")
    return timeout


def run_file(path: Path | str, *, runtime: str = "node", timeout_s: float = 10,
             max_output_bytes: int = 1_048_576, cwd: Path | str | None = None,
             args: Iterable[str] = ()) -> JSResult:
    """Run a real JS module. Relative imports resolve normally from the file.

    Output spools to temporary files, not unbounded RAM; capture is capped across
    stdout/stderr. Polling may overshoot the disk-output limit before termination.
    Nonzero exit codes return diagnostics; require_success raises explicitly.
    Timeout/output failure terminates and waits for the main runtime process.
    This is not a sandbox and does not supervise spawned child processes.
    """
    timeout = _limits(timeout_s, max_output_bytes)
    if isinstance(args, (str, bytes)):
        raise JSRunnerError("INVALID_INPUT", "args must be an iterable of strings")
    arguments = tuple(args)
    if not all(isinstance(argument, str) for argument in arguments):
        raise JSRunnerError("INVALID_INPUT", "args must contain strings")
    source = Path(path).resolve()
    if not source.is_file() or source.suffix.lower() not in (".js", ".mjs", ".cjs"):
        raise JSRunnerError("INVALID_SCRIPT", "path must name an existing .js/.mjs/.cjs file")
    directory = source.parent if cwd is None else Path(cwd).resolve()
    if not directory.is_dir():
        raise JSRunnerError("INVALID_INPUT", "cwd must be an existing directory")
    selected, executable = _runtime(runtime)
    command = (executable, str(source), *arguments)
    started = time.monotonic()
    failure = None
    with tempfile.TemporaryFile("w+b") as stdout, tempfile.TemporaryFile("w+b") as stderr:
        process = subprocess.Popen(command, cwd=directory, stdin=subprocess.DEVNULL,
                                   stdout=stdout, stderr=stderr, shell=False)
        try:
            while process.poll() is None:
                size = os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size
                if size > max_output_bytes:
                    failure = "OUTPUT_LIMIT"
                    break
                remaining = started + timeout - time.monotonic()
                if remaining <= 0:
                    failure = "TIMEOUT"
                    break
                time.sleep(min(0.01, remaining))
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
        size = os.fstat(stdout.fileno()).st_size + os.fstat(stderr.fileno()).st_size
        if size > max_output_bytes and failure is None:
            failure = "OUTPUT_LIMIT"
        stdout.seek(0)
        stderr.seek(0)
        raw_out = stdout.read(max_output_bytes)
        raw_err = stderr.read(max_output_bytes - len(raw_out))
    if failure:
        raise JSRunnerError(failure, f"{selected} exceeded {failure.lower()}",
                            stdout_bytes=raw_out, stderr_bytes=raw_err)
    try:
        text_out, text_err = raw_out.decode("utf-8"), raw_err.decode("utf-8")
    except UnicodeDecodeError as error:
        raise JSRunnerError("INVALID_OUTPUT", "runtime output is not UTF-8",
                            stdout_bytes=raw_out, stderr_bytes=raw_err) from error
    return JSResult(selected, command, process.returncode, text_out, text_err,
                    time.monotonic() - started)


def run_source(source: str, *, module: str = "esm", runtime: str = "node",
               timeout_s: float = 10, max_output_bytes: int = 1_048_576,
               cwd: Path | str | None = None, args: Iterable[str] = ()) -> JSResult:
    """Run standalone source as ESM or CommonJS and remove its scratch module.

    cwd defaults to the caller's directory for filesystem operations. Relative
    module imports still resolve from scratch; use run_file for multi-file apps.
    """
    if not isinstance(source, str) or not source.strip():
        raise JSRunnerError("INVALID_SOURCE", "source must be a nonblank string")
    if module not in ("esm", "commonjs"):
        raise JSRunnerError("INVALID_INPUT", "module must be esm or commonjs")
    _limits(timeout_s, max_output_bytes)
    directory = Path.cwd() if cwd is None else Path(cwd).resolve()
    with tempfile.TemporaryDirectory(prefix="whisper-js-") as temporary:
        path = Path(temporary) / ("program.mjs" if module == "esm" else "program.cjs")
        try:
            path.write_text(source, encoding="utf-8")
        except UnicodeEncodeError as error:
            raise JSRunnerError("INVALID_SOURCE", "source must be valid UTF-8") from error
        return run_file(path, runtime=runtime, timeout_s=timeout_s,
                        max_output_bytes=max_output_bytes, cwd=directory, args=args)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v04" / "test_whisp_522_js_runner.py"), "-q"])
    if result == 0:
        print("WHISP_522_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
