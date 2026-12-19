"""WHISP-604: Full `whisper test` v2 discovering `fun test_*():` with timing & filter."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional


@dataclass(frozen=True)
class DiscoveredTest:
    file: Path
    name: str


@dataclass(frozen=True)
class TestCaseResult:
    name: str
    passed: bool
    duration_ms: float
    error: Optional[str] = None


_TEST_RE = re.compile(r"^\s*(?:fun|fn)\s+(test_[A-Za-z0-9_]+)\s*\(\s*\)")


def discover_wh_tests(root_dir: str | Path, name_filter: str = "") -> List[DiscoveredTest]:
    root = Path(root_dir)
    found: List[DiscoveredTest] = []
    for path in sorted(root.rglob("*.wh")):
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if m := _TEST_RE.match(line):
                tname = m.group(1)
                if not name_filter or name_filter in tname:
                    found.append(DiscoveredTest(file=path, name=tname))
    return found


def run_discovered_tests(
    tests: List[DiscoveredTest],
    executor: Callable[[DiscoveredTest], None],
) -> List[TestCaseResult]:
    results: List[TestCaseResult] = []
    for t in tests:
        t0 = time.perf_counter()
        try:
            executor(t)
            results.append(
                TestCaseResult(name=t.name, passed=True, duration_ms=(time.perf_counter() - t0) * 1000.0)
            )
        except Exception as exc:
            results.append(
                TestCaseResult(
                    name=t.name,
                    passed=False,
                    duration_ms=(time.perf_counter() - t0) * 1000.0,
                    error=str(exc),
                )
            )
    return results


def _self_check() -> None:
    assert _TEST_RE.match("fun test_ok():") is not None

