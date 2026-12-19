"""WHISP-385: Interactive diff approval prompt acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.tools.diff_apply import (  # noqa: E402
    DiffHunk,
    DiffApproval,
    DiffApprovalPrompt,
    generate_diff,
)


def test_generate_diff():
    """Test unified diff generation."""
    original = "let x = 1\nlet y = 2\n"
    modified = "let x = 1\nlet y = 3\n"
    diff = generate_diff(original, modified, "test.wh")
    assert "@@" in diff
    assert "-let y = 2" in diff
    assert "+let y = 3" in diff


def test_parse_unified_diff():
    """Test parsing a unified diff into hunks."""
    diff = """@@ -1,2 +1,2 @@
 let x = 1
-let y = 2
+let y = 3
"""
    prompt = DiffApprovalPrompt()
    hunks = prompt.parse_unified_diff(diff)
    assert len(hunks) == 1
    hunk = hunks[0]
    assert hunk.old_start == 1
    assert hunk.old_lines == 2
    assert hunk.new_start == 1
    assert hunk.new_lines == 2
    assert "-let y = 2" in hunk.lines
    assert "+let y = 3" in hunk.lines


def test_format_hunk():
    """Test hunk formatting for display."""
    prompt = DiffApprovalPrompt()
    hunk = DiffHunk(1, 2, 1, 2, [
        "@@ -1,2 +1,2 @@",
        " let x = 1",
        "-let y = 2",
        "+let y = 3",
    ])
    formatted = prompt.format_hunk(hunk, 0)
    assert "Hunk 1:" in formatted
    assert "let x = 1" in formatted
    assert "-let y = 2" in formatted
    assert "+let y = 3" in formatted


def test_diff_approval_approved():
    """Test approval with all hunks approved."""
    from io import StringIO

    diff = """@@ -1,2 +1,2 @@
 let x = 1
-let y = 2
+let y = 3
"""
    prompt = DiffApprovalPrompt(stdin=StringIO("y\n"), stdout=StringIO())
    approval = prompt.prompt_all(diff)
    assert approval.approved is True
    assert approval.hunks_approved == [0]
    assert approval.hunks_rejected == []


def test_diff_approval_rejected():
    """Test approval with hunk rejected."""
    from io import StringIO

    diff = """@@ -1,2 +1,2 @@
 let x = 1
-let y = 2
+let y = 3
"""
    prompt = DiffApprovalPrompt(stdin=StringIO("n\n"), stdout=StringIO())
    approval = prompt.prompt_all(diff)
    assert approval.approved is False
    assert approval.hunks_approved == []
    assert approval.hunks_rejected == [0]


def test_apply_approved_hunks():
    """Test applying approved hunks to original text."""
    original = "let x = 1\nlet y = 2\n"
    modified = "let x = 1\nlet y = 3\n"
    diff = generate_diff(original, modified, "test.wh")

    prompt = DiffApprovalPrompt()
    hunks = prompt.parse_unified_diff(diff)
    approval = DiffApproval(approved=True, hunks_approved=[0], hunks_rejected=[])

    result = prompt.apply_approved_hunks(original, diff, approval, hunks=hunks)
    assert "let y = 3" in result
    assert "let y = 2" not in result


def test_apply_partial_hunks():
    """Test applying only some hunks."""
    original = "let a = 1\nlet b = 2\nlet c = 3\n"
    modified = "let a = 1\nlet b = 4\nlet c = 5\n"
    diff = generate_diff(original, modified, "test.wh")

    prompt = DiffApprovalPrompt()
    hunks = prompt.parse_unified_diff(diff)
    # Approve the only hunk (difflib groups adjacent changes)
    approval = DiffApproval(approved=True, hunks_approved=[0], hunks_rejected=[])

    result = prompt.apply_approved_hunks(original, diff, approval, hunks=hunks)
    assert "let b = 4" in result  # Approved hunk applied
    assert "let c = 5" in result  # Approved hunk applied


def test_apply_no_hunks():
    """Test that rejecting all hunks leaves original unchanged."""
    original = "let x = 1\nlet y = 2\n"
    modified = "let x = 1\nlet y = 3\n"
    diff = generate_diff(original, modified, "test.wh")

    prompt = DiffApprovalPrompt()
    hunks = prompt.parse_unified_diff(diff)
    # Reject all hunks
    approval = DiffApproval(approved=False, hunks_approved=[], hunks_rejected=[0])

    result = prompt.apply_approved_hunks(original, diff, approval, hunks=hunks)
    assert result == original


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
