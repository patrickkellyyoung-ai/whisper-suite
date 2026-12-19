"""Diff approval prompt for `whisper fix --apply`."""

from __future__ import annotations

import difflib
import sys
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class DiffHunk:
    """A single hunk of a unified diff."""
    old_start: int
    old_lines: int
    new_start: int
    new_lines: int
    lines: List[str]


@dataclass
class DiffApproval:
    """Result of an interactive diff approval session."""
    approved: bool
    hunks_approved: List[int]
    hunks_rejected: List[int]


class DiffApprovalPrompt:
    """Interactive prompt for reviewing and approving diff hunks."""

    def __init__(self, stdin=None, stdout=None):
        self.stdin = stdin or sys.stdin
        self.stdout = stdout or sys.stdout

    def _write(self, text: str) -> None:
        self.stdout.write(text)
        self.stdout.flush()

    def _ensure_diff_newlines(self, diff_text: str) -> str:
        """Ensure diff text has proper newlines between lines for parsing."""
        # If difflib produced lines without terminators, split and rejoin
        if "\n" not in diff_text and diff_text:
            # No newlines at all - split on known patterns
            return diff_text.replace("--- ", "\n--- ").replace("+++ ", "\n+++ ").replace("@@ ", "\n@@ ")
        return diff_text

    def parse_unified_diff(self, diff_text: str) -> List[DiffHunk]:
        """Parse a unified diff string into hunks."""
        diff_text = self._ensure_diff_newlines(diff_text)
        hunks = []
        current = None
        for line in diff_text.splitlines():
            if line.startswith("@@"):
                # @@ -old_start,old_lines +new_start,new_lines @@
                parts = line.split()
                if len(parts) >= 3:
                    old_part = parts[1].lstrip("-")
                    new_part = parts[2].lstrip("+")
                    try:
                        old_start, old_lines = map(int, old_part.split(","))
                        new_start, new_lines = map(int, new_part.split(","))
                    except ValueError:
                        old_start, old_lines, new_start, new_lines = 1, 0, 1, 0
                    current = DiffHunk(old_start, old_lines, new_start, new_lines, [line])
                    hunks.append(current)
            elif current is not None:
                current.lines.append(line)
        return hunks

    def format_hunk(self, hunk: DiffHunk, index: int) -> str:
        """Format a hunk for display."""
        header = f"Hunk {index + 1}: @@ -{hunk.old_start},{hunk.old_lines} +{hunk.new_start},{hunk.new_lines} @@"
        body = "\n".join(hunk.lines[1:])  # Skip the @@ line
        return f"{header}\n{body}\n"

    def prompt_hunk(self, hunk: DiffHunk, index: int, total: int) -> bool:
        """Prompt user to approve/reject a single hunk. Returns True if approved."""
        self._write(f"\n--- Hunk {index + 1}/{total} ---\n")
        self._write(self.format_hunk(hunk, index))
        self._write("Apply this hunk? [y/n/q] (y=yes, n=no, q=quit): ")
        response = self.stdin.readline().strip().lower()
        if response in ("y", "yes", ""):
            return True
        elif response in ("n", "no"):
            return False
        elif response in ("q", "quit"):
            raise KeyboardInterrupt("User quit")
        else:
            # Default to yes for unknown input
            return True

    def prompt_all(self, diff_text: str) -> DiffApproval:
        """Prompt for all hunks in a diff. Returns approval result."""
        diff_text = self._ensure_diff_newlines(diff_text)
        hunks = self.parse_unified_diff(diff_text)
        if not hunks:
            return DiffApproval(approved=True, hunks_approved=[], hunks_rejected=[])

        approved = []
        rejected = []
        try:
            for i, hunk in enumerate(hunks):
                if self.prompt_hunk(hunk, i, len(hunks)):
                    approved.append(i)
                else:
                    rejected.append(i)
        except KeyboardInterrupt:
            # User quit - reject remaining hunks
            for i in range(len(hunks)):
                if i not in approved and i not in rejected:
                    rejected.append(i)
            return DiffApproval(approved=False, hunks_approved=approved, hunks_rejected=rejected)

        return DiffApproval(
            approved=len(rejected) == 0,
            hunks_approved=approved,
            hunks_rejected=rejected,
        )

    def apply_approved_hunks(
        self, original: str, diff_text: str, approval: DiffApproval, hunks: List[DiffHunk]
    ) -> str:
        """Apply only the approved hunks from a diff to the original text."""
        if not approval.hunks_approved:
            return original

        if hunks is None:
            hunks = self.parse_unified_diff(diff_text)

        lines = original.splitlines()

        # Apply hunks in reverse order to preserve line numbers
        for hunk_idx in sorted(approval.hunks_approved, reverse=True):
            if hunk_idx >= len(hunks):
                continue
            hunk = hunks[hunk_idx]
            # Extract new lines from hunk (lines starting with '+' but not '+++')
            new_lines = []
            for line in hunk.lines[1:]:  # Skip @@ line
                if line.startswith("+") and not line.startswith("+++"):
                    new_lines.append(line[1:])
                elif line.startswith(" "):
                    # Context line - keep as is (already in original)
                    pass

            # Replace old lines with new lines
            start_idx = hunk.old_start - 1
            end_idx = start_idx + hunk.old_lines
            if start_idx < 0 or end_idx > len(lines):
                continue
            lines[start_idx:end_idx] = new_lines

        return "\n".join(lines) + ("\n" if original.endswith("\n") else "")


def generate_diff(original: str, modified: str, filename: str = "file.wh") -> str:
    """Generate a unified diff between original and modified text."""
    original_lines = original.splitlines(keepends=True)
    modified_lines = modified.splitlines(keepends=True)
    diff = difflib.unified_diff(
        original_lines,
        modified_lines,
        fromfile=f"a/{filename}",
        tofile=f"b/{filename}",
        lineterm="\n",
    )
    return "".join(diff)


__all__ = [
    "DiffHunk",
    "DiffApproval",
    "DiffApprovalPrompt",
    "generate_diff",
]
