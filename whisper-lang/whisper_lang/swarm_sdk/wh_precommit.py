"""WHISP2-102-R2: Swarm CI pre-commit hook running ``whfmt``, ``whlint`` and ``wh test``.

A pre-commit gate for ``.wh`` sources in the Swarm SDK. Three stages,
each reported per file with findings:

* **whfmt** (``whisper_lang.tools.formatter_v2``) — every file must be
  already formatted (``is_formatted``); with ``fix_format=True`` the
  hook rewrites unformatted files in place instead of failing.
* **whlint** (``whisper_lang.tools.linter_v2``) — collects
  ``LintWarning``s; warnings fail the hook unless configured soft.
* **wh test** (``whisper_lang.tools.test_runner_v2``) — discovers
  ``fun/fn test_*():`` functions and runs them. The default executor
  shells out to the real CLI (``python -m whisper_lang.cli.main test
  <file>``) and attributes PASS/FAIL lines back to each test; an
  executor can be injected for embedding.

The CLI (``python -m whisper_lang.swarm_sdk.wh_precommit [paths...]``)
prints a human summary or ``--json`` report, and exits 1 on any
failure. Missing paths, oversized files and binary junk are reported
honestly rather than skipped silently.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from whisper_lang.tools.formatter_v2 import format_source, is_formatted
from whisper_lang.tools.linter_v2 import lint_source_v2
from whisper_lang.tools.test_runner_v2 import discover_wh_tests

TOKEN = "WHISP2-102-R2_OK"
MAX_FILE_BYTES_DEFAULT = 2_000_000

STAGES = ("fmt", "lint", "test")


@dataclass(frozen=True)
class StageFinding:
    stage: str
    file: str
    ok: bool
    message: str = ""
    line: int | None = None
    code: str | None = None

    def to_dict(self) -> dict:
        return {"stage": self.stage, "file": self.file, "ok": self.ok,
                "message": self.message, "line": self.line, "code": self.code}


@dataclass
class StageResult:
    name: str
    ok: bool = True
    skipped: bool = False
    skip_reason: str = ""
    findings: list[StageFinding] = field(default_factory=list)
    duration_ms: float = 0.0

    def fail(self, finding: StageFinding) -> None:
        self.findings.append(finding)
        if not finding.ok:
            self.ok = False

    def summary(self) -> str:
        if self.skipped:
            return f"{self.name}: SKIPPED ({self.skip_reason})"
        bad = [f for f in self.findings if not f.ok]
        status = "PASS" if self.ok else f"FAIL ({len(bad)} finding(s))"
        return f"{self.name}: {status} [{len(self.findings)} checked, {self.duration_ms:.1f} ms]"

    def to_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "skipped": self.skipped,
                "skip_reason": self.skip_reason,
                "duration_ms": round(self.duration_ms, 2),
                "findings": [f.to_dict() for f in self.findings]}


@dataclass
class HookConfig:
    fix_format: bool = False
    fail_on_lint_warnings: bool = True
    run_tests: bool = True
    style: str = "indent"
    max_file_bytes: int = MAX_FILE_BYTES_DEFAULT
    exclude_globs: tuple = ("**/vendor/**", "**/node_modules/**")
    test_timeout_s: float = 120.0

    def __post_init__(self):
        if self.style not in ("indent", "brace"):
            raise ValueError(f"style must be 'indent' or 'brace', got {self.style!r}")
        if self.max_file_bytes < 1:
            raise ValueError("max_file_bytes must be >= 1")
        if self.test_timeout_s <= 0:
            raise ValueError("test_timeout_s must be > 0")


@dataclass
class PrecommitReport:
    files: list[str]
    stages: list[StageResult]
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (not self.problems
                and all(s.ok or s.skipped for s in self.stages))

    def failed_stages(self) -> list[str]:
        return [s.name for s in self.stages if not s.ok and not s.skipped]

    def to_dict(self) -> dict:
        return {"ok": self.ok, "files": list(self.files),
                "problems": list(self.problems),
                "failed_stages": self.failed_stages(),
                "stages": [s.to_dict() for s in self.stages]}

    def render(self) -> str:
        lines = [f"wh pre-commit: {len(self.files)} file(s)"]
        for problem in self.problems:
            lines.append(f"  PROBLEM {problem}")
        for stage in self.stages:
            lines.append("  " + stage.summary())
            for finding in stage.findings:
                if finding.ok:
                    continue
                where = f"{finding.file}:{finding.line}" if finding.line else finding.file
                code = f" [{finding.code}]" if finding.code else ""
                lines.append(f"    {where}{code} {finding.message}")
        lines.append("  RESULT: " + ("PASS" if self.ok else "FAIL"))
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# File collection
# ---------------------------------------------------------------------------

def _excluded(path: Path, root: Path, globs: tuple) -> bool:
    try:
        rel = path.relative_to(root).as_posix()
    except ValueError:
        rel = path.as_posix()
    return any(fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(path.name, pattern)
               for pattern in globs)


def collect_wh_files(paths, config: HookConfig | None = None,
                     root: Path | None = None) -> tuple[list[Path], list[str]]:
    """Expand files/dirs to a sorted .wh file list plus problem strings."""
    config = config or HookConfig()
    root = root or Path.cwd()
    files: list[Path] = []
    problems: list[str] = []
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            problems.append(f"missing path: {raw}")
            continue
        if path.is_dir():
            candidates = sorted(path.rglob("*.wh"))
        else:
            candidates = [path]
        for candidate in candidates:
            if candidate.suffix != ".wh":
                problems.append(f"not a .wh file: {candidate}")
                continue
            if _excluded(candidate, root, config.exclude_globs):
                continue
            size = candidate.stat().st_size
            if size > config.max_file_bytes:
                problems.append(
                    f"oversized file ({size} bytes > {config.max_file_bytes}): {candidate}")
                continue
            if candidate not in files:
                files.append(candidate)
    return files, problems


def _read_source(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}: not valid UTF-8: {exc}") from exc


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------

def run_format_stage(files: list[Path], config: HookConfig) -> StageResult:
    stage = StageResult(name="fmt")
    started = time.perf_counter()
    for path in files:
        try:
            source = _read_source(path)
        except ValueError as exc:
            stage.fail(StageFinding("fmt", str(path), False, str(exc)))
            continue
        if is_formatted(source, style=config.style):
            stage.fail(StageFinding("fmt", str(path), True, "formatted"))
            continue
        if config.fix_format:
            path.write_text(format_source(source, style=config.style), encoding="utf-8")
            stage.fail(StageFinding("fmt", str(path), True, "reformatted in place"))
        else:
            stage.fail(StageFinding(
                "fmt", str(path), False,
                f"not formatted ({config.style} style); run with --fix to rewrite"))
    stage.duration_ms = (time.perf_counter() - started) * 1000
    return stage


def run_lint_stage(files: list[Path], config: HookConfig) -> StageResult:
    stage = StageResult(name="lint")
    started = time.perf_counter()
    for path in files:
        try:
            source = _read_source(path)
        except ValueError as exc:
            stage.fail(StageFinding("lint", str(path), False, str(exc)))
            continue
        warnings = lint_source_v2(source)
        if not warnings:
            stage.fail(StageFinding("lint", str(path), True, "clean"))
        for warning in warnings:
            stage.fail(StageFinding(
                "lint", str(path), not config.fail_on_lint_warnings,
                warning.message, line=warning.line, code=warning.code))
    stage.duration_ms = (time.perf_counter() - started) * 1000
    return stage


def cli_test_executor(path: Path, *, timeout_s: float = 120.0) -> dict:
    """Run the real CLI test runner for one file; map PASS/FAIL per test."""
    cmd = [sys.executable, "-m", "whisper_lang.cli.main", "test", str(path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    statuses: dict[str, tuple[bool, str]] = {}
    line_re = re.compile(r"^(PASS|FAIL|SKIP|ERROR)\s+(\S+)::(\S+)(?::\s*(.*))?$")
    for line in proc.stdout.splitlines():
        match = line_re.match(line.strip())
        if not match:
            continue
        label, _file, name, message = match.groups()
        statuses[name] = (label == "PASS", message or label)
    return {"exit_code": proc.returncode, "statuses": statuses,
            "stdout_tail": proc.stdout[-500:], "stderr_tail": proc.stderr[-500:]}


def run_test_stage(files: list[Path], config: HookConfig,
                   executor=None) -> StageResult:
    stage = StageResult(name="test")
    if not config.run_tests:
        stage.skipped = True
        stage.skip_reason = "disabled by config"
        return stage
    started = time.perf_counter()
    for path in files:
        tests = [t for t in discover_wh_tests(path.parent) if t.file == path]
        if not tests:
            stage.fail(StageFinding("test", str(path), True, "no test_* functions"))
            continue
        if executor is None:
            try:
                outcome = cli_test_executor(path, timeout_s=config.test_timeout_s)
            except subprocess.TimeoutExpired:
                stage.fail(StageFinding(
                    "test", str(path), False,
                    f"test run exceeded {config.test_timeout_s}s timeout"))
                continue
            except OSError as exc:
                stage.fail(StageFinding("test", str(path), False, f"cannot run tests: {exc}"))
                continue
            statuses = outcome["statuses"]
            for test in tests:
                passed, message = statuses.get(
                    test.name,
                    (outcome["exit_code"] == 0,
                     "not individually reported; file exit code "
                     f"{outcome['exit_code']}"))
                stage.fail(StageFinding("test", str(path), passed,
                                        f"{test.name}: {message}"))
        else:
            outcome = executor(path, tests)
            for test in tests:
                passed, message = outcome.get(test.name, (False, "executor gave no verdict"))
                stage.fail(StageFinding("test", str(path), passed,
                                        f"{test.name}: {message}"))
    stage.duration_ms = (time.perf_counter() - started) * 1000
    return stage


def run_precommit(paths, config: HookConfig | None = None, *,
                  executor=None, root: Path | None = None,
                  stages: tuple = STAGES) -> PrecommitReport:
    """Run the configured stages over paths; returns the full report."""
    config = config or HookConfig()
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        raise ValueError(f"unknown stages {unknown}; choose from {STAGES}")
    files, problems = collect_wh_files(paths, config, root=root)
    if not files and not problems:
        problems.append("no .wh files found in the given paths")
    results: list[StageResult] = []
    if files:
        if "fmt" in stages:
            results.append(run_format_stage(files, config))
        if "lint" in stages:
            results.append(run_lint_stage(files, config))
        if "test" in stages:
            results.append(run_test_stage(files, config, executor=executor))
    return PrecommitReport(files=[str(f) for f in files], stages=results,
                           problems=problems)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="wh-precommit",
        description="Swarm CI pre-commit hook: whfmt + whlint + wh test for .wh files")
    parser.add_argument("paths", nargs="*", default=["."],
                        help="files or directories to check (default: .)")
    parser.add_argument("--fix", action="store_true", help="reformat files in place")
    parser.add_argument("--style", choices=["indent", "brace"], default="indent")
    parser.add_argument("--no-tests", action="store_true", help="skip the wh test stage")
    parser.add_argument("--lint-soft", action="store_true",
                        help="lint warnings do not fail the hook")
    parser.add_argument("--skip", action="append", default=[],
                        choices=list(STAGES), help="skip a stage (repeatable)")
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    args = parser.parse_args(argv)

    config = HookConfig(fix_format=args.fix, style=args.style,
                        run_tests=not args.no_tests,
                        fail_on_lint_warnings=not args.lint_soft)
    stages = tuple(s for s in STAGES if s not in args.skip)
    report = run_precommit(args.paths, config, stages=stages)
    if args.json:
        payload = report.to_dict()
        payload["token"] = TOKEN if report.ok else None
        print(json.dumps(payload, indent=2))
    else:
        print(report.render())
        if report.ok:
            print(TOKEN)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TOKEN", "STAGES", "StageFinding", "StageResult", "HookConfig",
    "PrecommitReport", "collect_wh_files", "cli_test_executor",
    "run_format_stage", "run_lint_stage", "run_test_stage", "run_precommit",
    "main",
]
