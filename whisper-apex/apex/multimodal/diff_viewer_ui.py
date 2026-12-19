"""Workspace editor review: a unified preview and a stale-draft guard."""
from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apex.coding.diff_preview import generate_diff_preview

MAX_EDITOR_CHARS = 100_000


class DraftConflict(ValueError):
    """The file changed after the editor loaded it."""


def review_draft(path: str, original: str, proposed: str) -> dict:
    if not isinstance(original, str) or not isinstance(proposed, str):
        raise ValueError("Both original and proposed text are required")
    if max(len(original), len(proposed)) > MAX_EDITOR_CHARS:
        raise ValueError("Draft exceeds the workspace editor size limit")
    if "\r" in original or "\r" in proposed:
        raise ValueError("Draft text must use normalized newlines")
    if not isinstance(path, str) or not path or "\r" in path or "\n" in path:
        raise ValueError("A single-line file path is required")
    preview = generate_diff_preview(path, original, proposed)
    return {
        "diff": preview.unified_diff,
        "warnings": preview.reasons,
        "changed": original != proposed,
    }


def save_reviewed_draft(target: Path, expected: str, proposed: str) -> None:
    review_draft(target.name, expected, proposed)
    if target.read_text(encoding="utf-8") != expected:
        raise DraftConflict("File changed on disk; reopen it before accepting a draft")
    if expected != proposed:
        target.write_text(proposed, encoding="utf-8")


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_apex2_100_diff_viewer_ui.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("APEX2-100-R2 DIFF VIEWER PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
