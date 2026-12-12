"""APEX-070: post-repair regression validator.

Runs the relevant pytest suite after a coding repair and blocks task
completion when regressions appear. Two modes:

* **No baseline:** any test failure (or collection error / nonzero exit)
  blocks.
* **Baseline recorded** (``record_baseline``): outcomes are captured to a
  JUnit XML snapshot; a later ``validate`` blocks only on *regressions* —
  tests that passed in the baseline and fail now. Pre-existing failures
  that fail identically in baseline and validation do not block (they are
  reported as known failures, not regressions), and fixes/new tests pass.

Suite execution is a real subprocess (``python -m pytest -q --junitxml``,
stdin DEVNULL so interactive shells in tests cannot block), with a
timeout. ``assert_completion_allowed`` turns a blocking report into a
typed ``RegressionBlockedError`` carrying the offending test ids.
"""
from __future__ import annotations

import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from apex.contracts import ApexError


class RegressionBlockedError(ApexError):
    def __init__(self, regressions: list[str], cause: str = ""):
        super().__init__(
            code="REGRESSION_BLOCKED",
            message=f"completion blocked: {len(regressions)} regression(s): {', '.join(regressions)}",
            recoverable=True, cause=cause)
        self.regressions = list(regressions)


@dataclass
class SuiteResult:
    returncode: int
    duration_s: float
    outcomes: dict[str, str] = field(default_factory=dict)  # nodeid-ish name -> passed/failed/skipped/error
    output_tail: str = ""

    @property
    def passed(self) -> bool:
        return self.returncode == 0

    @property
    def failures(self) -> list[str]:
        return sorted(n for n, o in self.outcomes.items() if o != "passed")


@dataclass
class RegressionReport:
    ok: bool
    result: SuiteResult
    regressions: list[str] = field(default_factory=list)
    known_failures: list[str] = field(default_factory=list)
    baseline_used: bool = False

    def raise_if_blocked(self) -> "RegressionReport":
        if not self.ok:
            raise RegressionBlockedError(self.regressions or self.result.failures,
                                         cause=self.result.output_tail[-500:])
        return self


class RegressionValidator:
    def __init__(self, repo_root: str | Path, targets: list[str] | None = None,
                 timeout: float = 900):
        self.root = Path(repo_root).resolve()
        self.targets = list(targets) if targets else ["tests"]
        self.timeout = timeout

    # -- execution ---------------------------------------------------------------
    def _run_suite(self, junit_path: Path) -> SuiteResult:
        cmd = [sys.executable, "-m", "pytest", *self.targets, "-q",
               f"--junitxml={junit_path}", "-p", "no:cacheprovider"]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(self.root), capture_output=True, text=True,
                              timeout=self.timeout, stdin=subprocess.DEVNULL)
        duration = time.perf_counter() - t0
        outcomes: dict[str, str] = {}
        if junit_path.is_file():
            outcomes = self._parse_junit(junit_path)
        return SuiteResult(returncode=proc.returncode, duration_s=duration,
                           outcomes=outcomes,
                           output_tail=(proc.stdout + proc.stderr)[-2000:])

    @staticmethod
    def _parse_junit(path: Path) -> dict[str, str]:
        outcomes: dict[str, str] = {}
        tree = ET.parse(path)
        for tc in tree.iter("testcase"):
            name = f"{tc.get('classname', '')}::{tc.get('name', '')}".strip(":")
            if tc.find("failure") is not None:
                outcomes[name] = "failed"
            elif tc.find("error") is not None:
                outcomes[name] = "error"
            elif tc.find("skipped") is not None:
                outcomes[name] = "skipped"
            else:
                outcomes[name] = "passed"
        return outcomes

    # -- baseline + validation ------------------------------------------------------
    def record_baseline(self, baseline_path: str | Path) -> SuiteResult:
        """Run the suite and persist per-test outcomes as the regression baseline."""
        result = self._run_suite(Path(baseline_path).with_suffix(".run.xml"))
        baseline = Path(baseline_path)
        baseline.parent.mkdir(parents=True, exist_ok=True)
        import json
        baseline.write_text(json.dumps({"outcomes": result.outcomes,
                                        "returncode": result.returncode}, indent=2),
                            encoding="utf-8")
        return result

    def validate(self, baseline_path: str | Path | None = None) -> RegressionReport:
        result = self._run_suite(self.root / ".regression-latest.xml")
        if baseline_path is None or not Path(baseline_path).is_file():
            return RegressionReport(ok=result.passed, result=result,
                                    regressions=result.failures, baseline_used=False)
        import json
        baseline = json.loads(Path(baseline_path).read_text(encoding="utf-8"))["outcomes"]
        regressions = sorted(n for n, o in result.outcomes.items()
                             if o != "passed" and baseline.get(n) == "passed")
        known = sorted(n for n, o in result.outcomes.items()
                       if o != "passed" and baseline.get(n) not in (None, "passed"))
        # Collection errors (no outcomes at all) block even with a baseline.
        ok = not regressions and (result.returncode == 0 or bool(result.outcomes))
        if not result.outcomes and result.returncode != 0:
            regressions = regressions or ["<suite collection/execution error>"]
            ok = False
        return RegressionReport(ok=ok, result=result, regressions=regressions,
                                known_failures=known, baseline_used=True)

    def assert_completion_allowed(self, baseline_path: str | Path | None = None) -> RegressionReport:
        return self.validate(baseline_path).raise_if_blocked()
