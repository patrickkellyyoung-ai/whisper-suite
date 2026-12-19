"""WHISP-107: built-in test runner (`whisper test`).

Discovers ``test_*`` functions in ``.wh`` files, executes each in a fresh
copy of the module environment (module-level statements run once per
file), and reports pass/fail/skip per test with the process exit code
non-zero iff anything failed or errored. A ``skip("reason")`` statement
marks a test skipped. Files without any ``test_*`` function are treated
as programs by the CLI (see ``whisper_lang.cli.main``); this runner is
the discovery/execution engine both paths share.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.cli.main import WhisperCLIError, run_source

_FN_RE = re.compile(r"^fn\s+(test_\w+)\s*\([^)]*\)\s*:\s*$")
_SKIP_RE = re.compile(r"^skip\((?:\"([^\"]*)\"|'([^']*)')\)\s*$")


class _Skip(Exception):
    pass


@dataclass
class TestCaseResult:
    file: str
    name: str
    status: str  # passed | failed | skipped | error
    duration_ms: float = 0.0
    output: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return {**self.__dict__}


@dataclass
class TestRunReport:
    results: list[TestCaseResult] = field(default_factory=list)

    @property
    def exit_code(self) -> int:
        return 1 if any(r.status in ("failed", "error") for r in self.results) else 0

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    def counts(self) -> dict[str, int]:
        out = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
        for r in self.results:
            out[r.status] = out.get(r.status, 0) + 1
        return out

    def to_dict(self) -> dict:
        return {"exit_code": self.exit_code, "counts": self.counts(),
                "results": [r.to_dict() for r in self.results]}


def parse_test_file(source: str) -> tuple[list[str], dict[str, list[str]]]:
    """Split a .wh source into (module-level lines, {test_name: body lines})."""
    module_lines: list[str] = []
    tests: dict[str, list[str]] = {}
    current: str | None = None
    for raw in source.splitlines():
        stripped = raw.strip()
        m = _FN_RE.match(raw.strip()) if raw[:1] not in (" ", "\t") else None
        any_fn = re.match(r"^fn\s+(\w+)\s*\([^)]*\)\s*:\s*$", raw.strip()) \
            if raw[:1] not in (" ", "\t") else None
        if any_fn and not m:
            current = "__skip__"  # non-test function: exclude header+body from module env
            continue
        if m:
            current = m.group(1)
            tests.setdefault(current, [])
            continue
        if current is not None:
            if raw[:1] in (" ", "\t") and stripped:
                if current != "__skip__":
                    tests[current].append(raw.lstrip())
                continue
            if not stripped:
                if current != "__skip__":
                    tests[current].append("")
                continue
            current = None  # dedent ends the function body
        module_lines.append(raw)
    return module_lines, tests


def discover_files(target: str | Path) -> list[Path]:
    p = Path(target)
    if p.is_file():
        return [p]
    return sorted(q for q in p.rglob("*.wh") if q.is_file())


def has_tests(path: Path) -> bool:
    try:
        _, tests = parse_test_file(path.read_text(encoding="utf-8"))
    except OSError:
        return False
    return bool(tests)


def run_test_files(files: list[Path]) -> TestRunReport:
    report = TestRunReport()
    for path in files:
        source = path.read_text(encoding="utf-8")
        module_lines, tests = parse_test_file(source)
        module_source = "\n".join(module_lines)
        module_env: dict = {}
        module_error: str | None = None
        try:
            _, module_env = run_source(module_source, {}) if module_source.strip() else ([], {})
        except Exception as exc:  # noqa: BLE001 - reported per test below
            module_error = f"module setup failed: {exc}"
        for name in sorted(tests):
            body_src = "\n".join(tests[name])
            result = TestCaseResult(file=str(path), name=name, status="passed")
            t0 = time.perf_counter()
            if module_error:
                result.status, result.message = "error", module_error
            else:
                # skip("reason") anywhere in the body marks the whole test skipped.
                skip_match = None
                for line in tests[name]:
                    sm = _SKIP_RE.match(line.strip())
                    if sm:
                        skip_match = sm.group(1) or sm.group(2) or ""
                        break
                if skip_match is not None:
                    result.status, result.message = "skipped", skip_match
                else:
                    try:
                        out, _ = run_source(body_src, dict(module_env))
                        result.output = "\n".join(out)
                    except WhisperCLIError as exc:
                        result.status, result.message = "failed", str(exc)
                    except Exception as exc:  # noqa: BLE001
                        result.status, result.message = "error", f"{type(exc).__name__}: {exc}"
            result.duration_ms = (time.perf_counter() - t0) * 1000.0
            report.results.append(result)
    return report


def discover_and_run(target: str | Path) -> TestRunReport:
    files = [f for f in discover_files(target) if has_tests(f)]
    return run_test_files(files)
