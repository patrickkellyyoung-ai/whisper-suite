"""APEX-075: Pull-request & review patch packager."""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class FileChange:
    path: str
    before: str
    after: str


@dataclass(frozen=True)
class PrPackage:
    title: str
    summary: str
    unified_patch: str
    files_changed: List[str]
    test_evidence: List[Dict[str, Any]] = field(default_factory=list)


def package_pr(
    title: str,
    summary: str,
    changes: List[FileChange],
    test_evidence: List[Dict[str, Any]],
) -> PrPackage:
    """Generate a review-ready unified patch, change summary, and linked test evidence bundle."""
    patches: List[str] = []
    files_changed: List[str] = []

    for ch in changes:
        files_changed.append(ch.path)
        diff_lines = list(
            difflib.unified_diff(
                ch.before.splitlines(keepends=True),
                ch.after.splitlines(keepends=True),
                fromfile=f"a/{ch.path}",
                tofile=f"b/{ch.path}",
            )
        )
        patches.append("".join(diff_lines))

    return PrPackage(
        title=title,
        summary=summary,
        unified_patch="\n".join(p for p in patches if p),
        files_changed=files_changed,
        test_evidence=list(test_evidence),
    )
