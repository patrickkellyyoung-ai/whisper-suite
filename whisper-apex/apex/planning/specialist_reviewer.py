"""APEX-094: Independent reviewer specialist inspecting diffs and reporting reproducible defects."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class ReviewFinding:
    severity: str  # "error" | "warning"
    line_no: int
    message: str


@dataclass(frozen=True)
class ReviewReport:
    approved: bool
    findings: List[ReviewFinding]


class SpecialistReviewer:
    """Independent code & test reviewer inspecting unified diffs."""

    _RULES = (
        (re.compile(r"^\+.*\bexcept\s*:"), "error", "Bare 'except:' swallows KeyboardInterrupt/SystemExit"),
        (re.compile(r"^\+.*\bassert\s+True\b"), "error", "Dummy assertion 'assert True' detected"),
        (re.compile(r"^\+.*\beval\s*\("), "error", "Unsafe 'eval()' call introduced in diff"),
        (re.compile(r"^\+.*(password|api_key|secret)\s*=\s*['\"][^'\"]+['\"]", re.I), "error", "Hardcoded credential/secret in diff"),
    )

    def review_diff(self, unified_diff: str) -> ReviewReport:
        findings: List[ReviewFinding] = []
        for idx, line in enumerate(unified_diff.splitlines(), start=1):
            if line.startswith("+++"):
                continue
            for pattern, severity, msg in self._RULES:
                if pattern.search(line):
                    findings.append(ReviewFinding(severity=severity, line_no=idx, message=msg))
        approved = not any(f.severity == "error" for f in findings)
        return ReviewReport(approved=approved, findings=findings)
