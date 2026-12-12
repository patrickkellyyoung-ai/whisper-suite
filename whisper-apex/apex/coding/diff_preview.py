"""Unified diff preview and approval gate for Whisper APEX.

Generates human-readable unified diffs and requires confirmation for large
or protected-file changes, allowing callers to inspect and reject diffs.
"""
from __future__ import annotations

import difflib
import fnmatch
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional


DEFAULT_PROTECTED_PATTERNS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*secrets*",
    "*credentials*",
    "firestore.rules",
    "agora_ledger.py",
)


@dataclass
class DiffPreview:
    """Human-readable unified diff and risk metadata for a proposed file edit."""

    path: str
    unified_diff: str
    added_lines: int
    removed_lines: int
    is_protected: bool
    requires_confirmation: bool
    reasons: List[str] = field(default_factory=list)

    @property
    def total_changed_lines(self) -> int:
        return self.added_lines + self.removed_lines


@dataclass
class ApprovalDecision:
    """Result of inspecting and approving/rejecting a proposed diff."""

    approved: bool
    reason: str
    preview: DiffPreview


def is_protected_path(
    path: str,
    protected_patterns: Iterable[str] = DEFAULT_PROTECTED_PATTERNS,
) -> bool:
    """Return True if `path` or its basename matches any protected pattern."""
    norm = path.replace("\\", "/").lower()
    base = Path(norm).name
    for pat in protected_patterns:
        p = pat.lower()
        if fnmatch.fnmatch(base, p) or fnmatch.fnmatch(norm, p):
            return True
    return False


def generate_diff_preview(
    path: str,
    before: str,
    after: str,
    large_change_threshold: int = 50,
    protected_patterns: Iterable[str] = DEFAULT_PROTECTED_PATTERNS,
) -> DiffPreview:
    """Generate a unified diff and evaluate whether confirmation is required."""
    before_lines = before.splitlines(keepends=True)
    after_lines = after.splitlines(keepends=True)
    diff_lines = list(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            lineterm="\n",
        )
    )
    unified = "".join(diff_lines)

    added = sum(
        1 for line in diff_lines if line.startswith("+") and not line.startswith("+++")
    )
    removed = sum(
        1 for line in diff_lines if line.startswith("-") and not line.startswith("---")
    )
    protected = is_protected_path(path, protected_patterns=protected_patterns)

    reasons: List[str] = []
    if protected:
        reasons.append(f"protected file pattern matched: {path}")
    if (added + removed) >= large_change_threshold:
        reasons.append(
            f"large change ({added + removed} lines >= threshold {large_change_threshold})"
        )

    return DiffPreview(
        path=path,
        unified_diff=unified,
        added_lines=added,
        removed_lines=removed,
        is_protected=protected,
        requires_confirmation=bool(reasons),
        reasons=reasons,
    )


class DiffApprovalGate:
    """Inspects proposed diffs and enforces confirmation for risky edits."""

    def __init__(
        self,
        large_change_threshold: int = 50,
        protected_patterns: Iterable[str] = DEFAULT_PROTECTED_PATTERNS,
    ) -> None:
        self.large_change_threshold = max(1, int(large_change_threshold))
        self.protected_patterns = tuple(protected_patterns)

    def preview(self, path: str, before: str, after: str) -> DiffPreview:
        return generate_diff_preview(
            path=path,
            before=before,
            after=after,
            large_change_threshold=self.large_change_threshold,
            protected_patterns=self.protected_patterns,
        )

    def evaluate(
        self,
        preview: DiffPreview,
        confirm_cb: Optional[Callable[[DiffPreview], bool]] = None,
    ) -> ApprovalDecision:
        if not preview.requires_confirmation:
            return ApprovalDecision(approved=True, reason="auto-approved", preview=preview)
        if confirm_cb is None:
            return ApprovalDecision(
                approved=False,
                reason="rejected: confirmation required (" + "; ".join(preview.reasons) + ")",
                preview=preview,
            )
        if confirm_cb(preview):
            return ApprovalDecision(approved=True, reason="confirmed by reviewer", preview=preview)
        return ApprovalDecision(
            approved=False,
            reason="rejected by reviewer",
            preview=preview,
        )


def main() -> int:
    gate = DiffApprovalGate(large_change_threshold=5)
    small = gate.preview("app.py", "x = 1\n", "x = 2\n")
    assert not small.requires_confirmation
    assert gate.evaluate(small).approved is True

    prot = gate.preview(".env", "API_KEY=old\n", "API_KEY=new\n")
    assert prot.is_protected and prot.requires_confirmation
    assert gate.evaluate(prot, confirm_cb=lambda _p: False).approved is False

    print("APEX-059 DIFF PREVIEW PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
