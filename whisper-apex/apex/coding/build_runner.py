"""Real build executor (APEX-062).

Runs the actual build command a repository implies, captures compiler
diagnostics, and propagates the process exit code without ever softening it:
``ok`` is true only when the process started, finished inside the timeout,
and exited 0. A missing toolchain, a timeout, or a non-zero exit is always a
failure - there is no fallback that turns a broken build into a green one.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

DEFAULT_TIMEOUT = 600
DEFAULT_MAX_OUTPUT = 200_000
TAIL_CHARS = 4000


class BuildError(Exception):
    """Raised when a build cannot even be attempted (bad root, empty argv)."""


@dataclass
class Diagnostic:
    """One compiler/problem line reduced to structured fields."""

    file: str | None
    line: int | None
    column: int | None
    severity: str
    message: str
    code: str | None = None
    tool: str = "generic"

    def to_dict(self) -> dict:
        return {
            "file": self.file,
            "line": self.line,
            "column": self.column,
            "severity": self.severity,
            "message": self.message,
            "code": self.code,
            "tool": self.tool,
        }


@dataclass
class BuildResult:
    """Outcome of one real build invocation."""

    ok: bool
    exit_code: int | None
    argv: list[str]
    cwd: str
    duration_s: float = 0.0
    stdout: str = ""
    stderr: str = ""
    diagnostics: list[Diagnostic] = field(default_factory=list)
    timed_out: bool = False
    tool_missing: bool = False
    output_truncated: bool = False
    error: str | None = None

    def summary(self) -> str:
        if self.ok:
            return f"build succeeded in {self.duration_s:.2f}s"
        if self.tool_missing:
            return f"build could not start: {self.error}"
        if self.timed_out:
            return f"build timed out after {self.duration_s:.2f}s"
        count = len(self.diagnostics)
        return f"build FAILED with exit code {self.exit_code} ({count} diagnostics)"

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "exit_code": self.exit_code,
            "argv": list(self.argv),
            "cwd": self.cwd,
            "duration_s": self.duration_s,
            "timed_out": self.timed_out,
            "tool_missing": self.tool_missing,
            "output_truncated": self.output_truncated,
            "error": self.error,
            "summary": self.summary(),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "stdout_tail": self.stdout[-TAIL_CHARS:],
            "stderr_tail": self.stderr[-TAIL_CHARS:],
        }


# gcc/clang/tsc: "path:12:5: error: message" (severity may be warning/note)
_GNU_DIAG = re.compile(
    r"^(?P<file>[^\s:][^:]*?):(?P<line>\d+):(?:(?P<col>\d+):)?\s*"
    r"(?P<sev>fatal error|error|warning|note)\s*:\s*(?P<msg>.+)$",
    re.IGNORECASE,
)
# rustc: "error[E0425]: cannot find value" with a following "  --> src/x.rs:3:9"
_RUST_DIAG = re.compile(
    r"^(?P<sev>error|warning)(?:\[(?P<code>E\d{4})\])?:\s*(?P<msg>.+)$"
)
_RUST_LOC = re.compile(r"^\s*-->\s*(?P<file>[^:]+):(?P<line>\d+):(?P<col>\d+)")
# python: '  File "x.py", line 4' followed by 'SyntaxError: ...'
_PY_LOC = re.compile(r'^\s*File "(?P<file>[^"]+)", line (?P<line>\d+)')
_PY_ERR = re.compile(r"^(?P<sev>SyntaxError|IndentationError|TabError|NameError|TypeError"
                     r"|ValueError|ImportError|ModuleNotFoundError|AttributeError"
                     r"|RuntimeError|ZeroDivisionError)(?::\s*(?P<msg>.*))?$")


def parse_diagnostics(text: str, tool: str = "generic") -> list[Diagnostic]:
    """Extract structured diagnostics from real compiler/interpreter output."""
    found: list[Diagnostic] = []
    pending_rust: Diagnostic | None = None
    pending_py: Diagnostic | None = None

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue

        gnu = _GNU_DIAG.match(line.strip())
        if gnu:
            severe = gnu.group("sev").lower()
            severity = "error" if "error" in severe else severe
            found.append(Diagnostic(
                file=gnu.group("file"),
                line=int(gnu.group("line")),
                column=int(gnu.group("col")) if gnu.group("col") else None,
                severity=severity,
                message=gnu.group("msg").strip(),
                tool="gnu" if tool == "generic" else tool,
            ))
            pending_rust = pending_py = None
            continue

        rust = _RUST_DIAG.match(line.strip())
        if rust:
            pending_rust = Diagnostic(
                file=None, line=None, column=None,
                severity=rust.group("sev"),
                message=rust.group("msg").strip(),
                code=rust.group("code"),
                tool="rustc",
            )
            found.append(pending_rust)
            pending_py = None
            continue

        loc = _RUST_LOC.match(raw)
        if loc and pending_rust is not None and pending_rust.file is None:
            pending_rust.file = loc.group("file").strip()
            pending_rust.line = int(loc.group("line"))
            pending_rust.column = int(loc.group("col"))
            continue

        py_loc = _PY_LOC.match(raw)
        if py_loc:
            pending_py = {"file": py_loc.group("file"), "line": int(py_loc.group("line"))}
            continue

        py_err = _PY_ERR.match(line.strip())
        if py_err:
            severity = "error" if py_err.group("sev") not in {"SyntaxWarning"} else "warning"
            found.append(Diagnostic(
                file=(pending_py or {}).get("file"),
                line=(pending_py or {}).get("line"),
                column=None,
                severity=severity,
                message=f"{py_err.group('sev')}: {(py_err.group('msg') or '').strip()}".strip(),
                code=py_err.group("sev"),
                tool="python",
            ))
            pending_py = None
            continue

    return found


def _cap(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit], True


def run_build(
    root: str | os.PathLike[str],
    argv: Sequence[str],
    *,
    timeout: float = DEFAULT_TIMEOUT,
    max_output: int = DEFAULT_MAX_OUTPUT,
    env: dict[str, str] | None = None,
    tool: str = "generic",
) -> BuildResult:
    """Run one real build command inside ``root`` and report exactly what happened."""
    if not argv:
        raise BuildError("argv must not be empty")
    base = Path(root)
    if not base.is_dir():
        raise BuildError(f"build root is not a directory: {base}")
    if timeout <= 0:
        raise BuildError("timeout must be positive")
    program = str(argv[0])
    resolved = shutil.which(program)
    if resolved is None and not Path(program).exists():
        return BuildResult(
            ok=False,
            exit_code=None,
            argv=[str(a) for a in argv],
            cwd=str(base),
            tool_missing=True,
            error=f"tool not found on PATH: {program}",
        )

    started = time.monotonic()
    try:
        proc = subprocess.run(
            [str(a) for a in argv],
            cwd=str(base),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            env={**os.environ, **(env or {})},
        )
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - started
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):  # pragma: no cover - text=True asks for str
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):  # pragma: no cover
            stderr = stderr.decode("utf-8", "replace")
        stdout, cut_out = _cap(stdout, max_output)
        stderr, cut_err = _cap(stderr, max_output)
        return BuildResult(
            ok=False,
            exit_code=None,
            argv=[str(a) for a in argv],
            cwd=str(base),
            duration_s=elapsed,
            stdout=stdout,
            stderr=stderr,
            diagnostics=parse_diagnostics(stdout + "\n" + stderr, tool),
            timed_out=True,
            output_truncated=cut_out or cut_err,
            error=f"build exceeded {timeout}s timeout",
        )

    elapsed = time.monotonic() - started
    stdout, cut_out = _cap(proc.stdout or "", max_output)
    stderr, cut_err = _cap(proc.stderr or "", max_output)
    combined = stdout + "\n" + stderr
    return BuildResult(
        ok=proc.returncode == 0,
        exit_code=proc.returncode,
        argv=[str(a) for a in argv],
        cwd=str(base),
        duration_s=elapsed,
        stdout=stdout,
        stderr=stderr,
        diagnostics=parse_diagnostics(combined, tool),
        timed_out=False,
        output_truncated=cut_out or cut_err,
        error=None if proc.returncode == 0 else f"build exited with code {proc.returncode}",
    )


def detect_build_request(root: str | os.PathLike[str]) -> tuple[list[str], str] | None:
    """Pick a real build command for ``root`` using the repository detector."""
    from apex.coding.build_detect import detect_build_system

    detection = detect_build_system(root)
    for system in detection.systems:
        for kind in ("build", "configure", "install"):
            command = system.command(kind)
            if command is not None and command.available:
                return list(command.argv), system.name
    return None


def build_project(
    root: str | os.PathLike[str],
    argv: Sequence[str] | None = None,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> BuildResult:
    """Build ``root`` with an explicit command or the auto-detected one.

    When nothing runnable is detected the result is a failure with
    ``tool_missing`` set - never a silent pass.
    """
    base = Path(root)
    if not base.is_dir():
        raise BuildError(f"build root is not a directory: {base}")
    if argv:
        return run_build(base, argv, timeout=timeout)

    request = detect_build_request(base)
    if request is None:
        return BuildResult(
            ok=False,
            exit_code=None,
            argv=[],
            cwd=str(base),
            tool_missing=True,
            error="no runnable build command detected for this repository",
        )
    detected_argv, system = request
    result = run_build(base, detected_argv, timeout=timeout, tool=system)
    result.error = result.error if result.ok else (result.error or "build failed")
    return result


def _self_test() -> None:
    diagnostics = parse_diagnostics(
        'src/main.c:10:5: error: expected ";" before "}"\n'
        "error[E0425]: cannot find value `x` in this scope\n"
        "  --> src/lib.rs:3:9\n"
        '  File "broken.py", line 2\n'
        "    return 1 +\n"
        "           ^\n"
        "SyntaxError: invalid syntax\n"
    )
    assert len(diagnostics) == 3, diagnostics
    assert diagnostics[0].severity == "error" and diagnostics[0].line == 10
    assert diagnostics[1].code == "E0425" and diagnostics[1].file == "src/lib.rs"
    assert diagnostics[2].tool == "python" and diagnostics[2].line == 2

    with __import__("tempfile").TemporaryDirectory() as tmp:
        root = Path(tmp)
        good = root / "good.py"
        good.write_text("VALUE = 1\n", encoding="utf-8")
        ok = run_build(root, [sys.executable, "-m", "py_compile", good.name])
        assert ok.ok is True and ok.exit_code == 0

        bad = root / "broken.py"
        bad.write_text("def f(:\n    pass\n", encoding="utf-8")
        failed = run_build(root, [sys.executable, "-m", "py_compile", bad.name])
        assert failed.ok is False
        assert failed.exit_code not in (0, None)
        assert any(d.severity == "error" for d in failed.diagnostics)

        missing = run_build(root, ["apex-tool-that-does-not-exist-xyz"])
        assert missing.ok is False and missing.tool_missing is True

    print("APEX_062_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _self_test()
        return 0
    result = build_project(args[0])
    print(result.summary())
    for diagnostic in result.diagnostics[:20]:
        location = f"{diagnostic.file}:{diagnostic.line}" if diagnostic.file else "?"
        print(f"  {diagnostic.severity}: {location} {diagnostic.message}")
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
