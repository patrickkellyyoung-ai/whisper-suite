"""APEX-064: test execution with structured result parsing.

Runs the real runners (pytest, cargo test, npm test) as subprocesses
and parses their output into exact structured counts - passed,
failed, skipped, errored - plus per-testcase records with failure
tracebacks:

* **pytest** results come from its JUnit XML report (parsed, not
  eyeballed): testcase classname/name, failure/error text, skipped
  markers, and exact suite counts.
* **cargo test** lines (``test <name> ... ok|FAILED|ignored``) are
  parsed per-testcase with the failures section carried as context.
* **npm test** summaries (Jest/Vitest style ``Tests: N passed, ...``)
  are parsed when present; otherwise the run collapses to a single
  pass/fail record keyed on the exit code - never invented counts.

Timeouts are first-class: a timed-out run returns `timed_out=True`
with an errored synthetic case instead of hanging the agent loop.
Nothing here executes untrusted test code beyond what the repo's own
test command already would - this module only runs the commands the
detected build system already declares.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TestCaseResult:
    name: str
    status: str  # passed | failed | skipped | error
    message: str = ""
    traceback: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "status": self.status,
                "message": self.message, "traceback": self.traceback}


@dataclass
class TestRunReport:
    runner: str  # pytest | cargo | npm
    argv: list[str]
    root: str
    exit_code: int
    duration_s: float
    timed_out: bool = False
    cases: list[TestCaseResult] = field(default_factory=list)
    output_tail: str = ""

    @property
    def counts(self) -> dict[str, int]:
        out = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
        for case in self.cases:
            out[case.status if case.status in out else "error"] += 1
        out["total"] = len(self.cases)
        return out

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.counts["failed"] == 0 \
            and self.counts["error"] == 0

    def to_dict(self) -> dict:
        return {"runner": self.runner, "argv": self.argv, "root": self.root,
                "exit_code": self.exit_code, "duration_s": round(self.duration_s, 3),
                "timed_out": self.timed_out, "counts": self.counts,
                "ok": self.ok,
                "cases": [c.to_dict() for c in self.cases],
                "output_tail": self.output_tail}


def _run(argv: list[str], cwd: Path, timeout: int) -> tuple[int, str, float, bool]:
    started = time.perf_counter()
    try:
        proc = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout or "") + (proc.stderr or ""), time.perf_counter() - started, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return -1, out + err, time.perf_counter() - started, True
    except OSError as exc:
        return -2, f"failed to launch {argv[0]!r}: {exc}", time.perf_counter() - started, False


def _tail(text: str, limit: int = 2000) -> str:
    return text[-limit:] if len(text) > limit else text


# ---------------------------------------------------------------------------
def _parse_junit(path: Path) -> list[TestCaseResult]:
    cases: list[TestCaseResult] = []
    tree = ET.parse(path)
    for testcase in tree.iter("testcase"):
        classname = testcase.get("classname", "")
        name = testcase.get("name", "")
        full = f"{classname}::{name}" if classname else name
        failure = testcase.find("failure")
        error = testcase.find("error")
        skipped = testcase.find("skipped")
        if failure is not None:
            cases.append(TestCaseResult(full, "failed",
                                        message=failure.get("message", ""),
                                        traceback=(failure.text or "").strip()))
        elif error is not None:
            cases.append(TestCaseResult(full, "error",
                                        message=error.get("message", ""),
                                        traceback=(error.text or "").strip()))
        elif skipped is not None:
            cases.append(TestCaseResult(full, "skipped",
                                        message=skipped.get("message", "")))
        else:
            cases.append(TestCaseResult(full, "passed"))
    return cases


def run_pytest(root: str | Path, targets: list[str] | None = None,
               timeout: int = 600, extra_args: list[str] | None = None) -> TestRunReport:
    """Run pytest with a JUnit report and parse exact per-test results."""
    root = Path(root)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        junit = Path(td) / "junit.xml"
        argv = [sys.executable, "-m", "pytest", "-q", f"--junitxml={junit}"]
        argv.extend(extra_args or [])
        argv.extend(targets or [])
        rc, out, dur, timed_out = _run(argv, root, timeout)
        cases: list[TestCaseResult] = []
        if junit.is_file():
            try:
                cases = _parse_junit(junit)
            except ET.ParseError as exc:
                cases = [TestCaseResult("<junit-parse>", "error",
                                        message=f"JUnit XML unparseable: {exc}")]
        if timed_out:
            cases = [TestCaseResult("<timeout>", "error",
                                    message=f"pytest exceeded {timeout}s")]
        elif not cases and rc == 5:
            cases = []  # no tests collected: honestly empty
        elif not cases and rc != 0:
            cases = [TestCaseResult("<collection>", "error",
                                    message="pytest produced no JUnit cases",
                                    traceback=_tail(out))]
        return TestRunReport(runner="pytest", argv=argv, root=str(root),
                             exit_code=rc, duration_s=dur, timed_out=timed_out,
                             cases=cases, output_tail=_tail(out))


# ---------------------------------------------------------------------------
_CARGO_LINE_RE = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)\b", re.M)


def parse_cargo_output(out: str) -> list[TestCaseResult]:
    cases: list[TestCaseResult] = []
    for m in _CARGO_LINE_RE.finditer(out):
        status = {"ok": "passed", "FAILED": "failed", "ignored": "skipped"}[m.group(2)]
        cases.append(TestCaseResult(m.group(1), status))
    if any(c.status == "failed" for c in cases):
        # Attach the failures: section (first failure's panic context) to
        # the first failed case - full text stays in output_tail.
        marker = out.find("failures:")
        if marker >= 0:
            section = out[marker: marker + 1200]
            for c in cases:
                if c.status == "failed":
                    c.traceback = _tail(section, 1200)
                    break
    return cases


def run_cargo(root: str | Path, test_filter: str | None = None,
              timeout: int = 1200) -> TestRunReport:
    root = Path(root)
    argv = ["cargo", "test"]
    if test_filter:
        argv.append(test_filter)
    rc, out, dur, timed_out = _run(argv, root, timeout)
    cases = parse_cargo_output(out) if not timed_out else [
        TestCaseResult("<timeout>", "error", message=f"cargo test exceeded {timeout}s")]
    if not cases and rc != 0 and not timed_out:
        cases = [TestCaseResult("<cargo>", "error",
                                message="cargo produced no test lines",
                                traceback=_tail(out))]
    return TestRunReport(runner="cargo", argv=argv, root=str(root),
                         exit_code=rc, duration_s=dur, timed_out=timed_out,
                         cases=cases, output_tail=_tail(out))


# ---------------------------------------------------------------------------
_NPM_SUMMARY_RE = re.compile(
    r"Tests?:\s+((?:\d+\s+(?:passed|failed|skipped|todo)[,\s]*)+)", re.I)


def parse_npm_output(out: str, exit_code: int) -> list[TestCaseResult]:
    cases: list[TestCaseResult] = []
    m = _NPM_SUMMARY_RE.search(out)
    if m:
        counts = {}
        for num, label in re.findall(r"(\d+)\s+(passed|failed|skipped|todo)", m.group(1)):
            counts[label] = counts.get(label, 0) + int(num)
        for _ in range(counts.get("passed", 0)):
            cases.append(TestCaseResult("<npm-passed>", "passed"))
        for _ in range(counts.get("failed", 0)):
            cases.append(TestCaseResult("<npm-failed>", "failed"))
        for _ in range(counts.get("skipped", 0) + counts.get("todo", 0)):
            cases.append(TestCaseResult("<npm-skipped>", "skipped"))
        if cases:
            return cases
    status = "passed" if exit_code == 0 else "failed"
    return [TestCaseResult("<npm test>", status,
                           message="" if exit_code == 0 else "npm test exited non-zero",
                           traceback="" if exit_code == 0 else _tail(out))]


def run_npm(root: str | Path, timeout: int = 600) -> TestRunReport:
    root = Path(root)
    argv = ["npm", "test"]
    rc, out, dur, timed_out = _run(argv, root, timeout)
    cases = ([TestCaseResult("<timeout>", "error", message=f"npm test exceeded {timeout}s")]
             if timed_out else parse_npm_output(out, rc))
    return TestRunReport(runner="npm", argv=argv, root=str(root),
                         exit_code=rc, duration_s=dur, timed_out=timed_out,
                         cases=cases, output_tail=_tail(out))


# ---------------------------------------------------------------------------
def run_all(root: str | Path, *, timeout: int = 1200) -> dict:
    """Run whichever real runners the detected manifests imply."""
    from apex.coding.test_discover import discover_files, npm_test_command  # noqa: PLC0415

    root = Path(root)
    reports: list[TestRunReport] = []
    files = discover_files(root)
    if any(f.language == "Python" for f in files):
        reports.append(run_pytest(root, timeout=timeout))
    if (root / "Cargo.toml").is_file():
        reports.append(run_cargo(root, timeout=timeout))
    if npm_test_command(root) is not None:
        reports.append(run_npm(root, timeout=timeout))
    totals = {"passed": 0, "failed": 0, "skipped": 0, "error": 0, "total": 0}
    for r in reports:
        for key in totals:
            totals[key] += r.counts[key]
    return {"root": str(root),
            "runs": [r.to_dict() for r in reports],
            "totals": totals,
            "ok": all(r.ok for r in reports) and bool(reports)}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = argv[0] if argv else "."
    report = run_all(root)
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TestCaseResult",
    "TestRunReport",
    "parse_cargo_output",
    "parse_npm_output",
    "run_all",
    "run_cargo",
    "run_npm",
    "run_pytest",
]
