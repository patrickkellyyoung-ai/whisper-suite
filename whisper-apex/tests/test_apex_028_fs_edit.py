"""APEX-028: Test targeted file editing tool detects stale targets and preserves surrounding lines."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.tools.fs_edit import EditConflictError, apply_targeted_edit, file_sha256


def test_targeted_edit_preserves_surrounding_and_detects_stale() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        f = Path(tmpdir) / "sample.py"
        original = "header = 1\nvalue = 'old'\nfooter = 2\n"
        f.write_text(original, encoding="utf-8")
        h0 = file_sha256(f)

        res = apply_targeted_edit(f, "value = 'old'", "value = 'new'", expected_sha256=h0)
        assert res.replacements == 1
        assert f.read_text(encoding="utf-8") == "header = 1\nvalue = 'new'\nfooter = 2\n"

        # Stale hash must raise EditConflictError
        try:
            apply_targeted_edit(f, "value = 'new'", "value = 'x'", expected_sha256=h0)
            raise AssertionError("Expected EditConflictError for stale hash")
        except EditConflictError:
            pass

        # Missing target must raise EditConflictError
        try:
            apply_targeted_edit(f, "nonexistent", "x")
            raise AssertionError("Expected EditConflictError for missing target")
        except EditConflictError:
            pass


if __name__ == "__main__":
    test_targeted_edit_preserves_surrounding_and_detects_stale()
    print("APEX-028 PASS: fs_edit detects stale targets/hashes and preserves surrounding lines.")
