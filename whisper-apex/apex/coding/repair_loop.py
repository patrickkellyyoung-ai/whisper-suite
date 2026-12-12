"""Bounded automated repair loop with diff tracking and test re-execution."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple


@dataclass(frozen=True)
class RepairAttempt:
    attempt: int
    diff: str
    passed: bool
    output: str


@dataclass(frozen=True)
class RepairResult:
    fixed: bool
    attempts: List[RepairAttempt]


def run_repair_loop(
    target_file: str,
    test_fn: Callable[[], Tuple[bool, str]],
    candidate_fixes: Sequence[Callable[[str], str]],
    max_retries: int = 3,
) -> RepairResult:
    """Apply bounded candidate fixes, rerun affected tests, and record every attempt's diff and result."""
    passed, _ = test_fn()
    if passed:
        return RepairResult(fixed=True, attempts=[])

    with open(target_file, "r", encoding="utf-8") as f:
        original = f.read()

    attempts: List[RepairAttempt] = []
    budget = min(max_retries, len(candidate_fixes))

    for idx in range(budget):
        new_content = candidate_fixes[idx](original)
        diff = "".join(
            difflib.unified_diff(
                original.splitlines(keepends=True),
                new_content.splitlines(keepends=True),
                fromfile=f"a/{target_file}",
                tofile=f"b/{target_file}",
            )
        )
        with open(target_file, "w", encoding="utf-8") as f:
            f.write(new_content)

        ok, out = test_fn()
        attempts.append(RepairAttempt(attempt=idx + 1, diff=diff, passed=ok, output=out))
        if ok:
            return RepairResult(fixed=True, attempts=attempts)

    # Restore original if budget exhausted without fix
    with open(target_file, "w", encoding="utf-8") as f:
        f.write(original)
    return RepairResult(fixed=False, attempts=attempts)
