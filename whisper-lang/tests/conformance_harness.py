"""Machine-readable conformance fixture harness for Whisper (.wh) VM and native compiler."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class ConformanceCase:
    name: str
    source_path: str
    source: str
    expected_stdout: str = ""
    expected_exit_code: int = 0
    expected_error_code: Optional[str] = None
    targets: Tuple[str, ...] = ("vm", "native")


@dataclass(frozen=True)
class CaseResult:
    name: str
    target: str
    passed: bool
    actual_stdout: str
    actual_exit_code: int
    actual_error_code: Optional[str] = None
    diff_reason: Optional[str] = None


RunnerFn = Callable[[ConformanceCase], Tuple[str, int, Optional[str]]]


def load_conformance_cases(fixture_dir: str | Path) -> List[ConformanceCase]:
    """Load `.wh` conformance cases and optional `.expect.json` sidecars from `fixture_dir`."""
    root = Path(fixture_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Fixture directory not found: {fixture_dir}")

    cases: List[ConformanceCase] = []
    for wh_path in sorted(root.rglob("*.wh")):
        source = wh_path.read_text(encoding="utf-8")
        sidecar = wh_path.with_suffix(".expect.json")
        if sidecar.is_file():
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
        else:
            meta = _parse_header_expectations(source)

        cases.append(
            ConformanceCase(
                name=wh_path.stem,
                source_path=str(wh_path),
                source=source,
                expected_stdout=meta.get("expected_stdout", ""),
                expected_exit_code=int(meta.get("expected_exit_code", 0)),
                expected_error_code=meta.get("expected_error_code"),
                targets=tuple(meta.get("targets", ("vm", "native"))),
            )
        )
    return cases


def _parse_header_expectations(source: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {}
    for line in source.splitlines():
        s = line.strip()
        if not s.startswith("//@"):
            continue
        key, _, val = s[3:].partition("=")
        key = key.strip()
        val = val.strip()
        if key == "stdout":
            meta["expected_stdout"] = val.replace("\\n", "\n")
        elif key == "exit":
            meta["expected_exit_code"] = int(val)
        elif key == "error":
            meta["expected_error_code"] = val
    return meta


def evaluate_case(case: ConformanceCase, target: str, runner: RunnerFn) -> CaseResult:
    actual_stdout, actual_exit, actual_err = runner(case)
    diffs: List[str] = []
    if actual_stdout != case.expected_stdout:
        diffs.append(f"stdout {actual_stdout!r} != {case.expected_stdout!r}")
    if actual_exit != case.expected_exit_code:
        diffs.append(f"exit {actual_exit} != {case.expected_exit_code}")
    if actual_err != case.expected_error_code:
        diffs.append(f"error {actual_err!r} != {case.expected_error_code!r}")

    return CaseResult(
        name=case.name,
        target=target,
        passed=len(diffs) == 0,
        actual_stdout=actual_stdout,
        actual_exit_code=actual_exit,
        actual_error_code=actual_err,
        diff_reason="; ".join(diffs) if diffs else None,
    )


def run_conformance_suite(
    cases: Sequence[ConformanceCase],
    runners: Dict[str, RunnerFn],
) -> Dict[str, Any]:
    results: List[CaseResult] = []
    for case in cases:
        for target in case.targets:
            if target not in runners:
                continue
            results.append(evaluate_case(case, target, runners[target]))

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed
    return {
        "total": len(results),
        "passed": passed,
        "failed": failed,
        "results": [r.__dict__ for r in results],
    }
