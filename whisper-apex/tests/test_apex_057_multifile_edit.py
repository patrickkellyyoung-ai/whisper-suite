"""Tests for APEX-057 (apex/coding/multifile_edit.py)."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.multifile_edit import FileEdit, MultiFileEditError, apply_multifile_edits


def test_multifile_edit_commit_and_rollback() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        f1 = os.path.join(tmpdir, "a.txt")
        f2 = os.path.join(tmpdir, "b.txt")
        with open(f1, "w", encoding="utf-8") as f:
            f.write("original-a")

        # 1. Successful atomic commit
        committed = apply_multifile_edits([
            FileEdit(f1, "updated-a"),
            FileEdit(f2, "created-b"),
        ])
        assert len(committed) == 2
        assert open(f1, encoding="utf-8").read() == "updated-a"
        assert open(f2, encoding="utf-8").read() == "created-b"

        # 2. Failure on 3rd edit (directory path) must roll back f1 and f3
        bad_dir = os.path.join(tmpdir, "is_a_dir")
        os.makedirs(bad_dir)
        f3 = os.path.join(tmpdir, "c_new.txt")
        rolled_back = False
        try:
            apply_multifile_edits([
                FileEdit(f1, "partial-a"),
                FileEdit(f3, "partial-c"),
                FileEdit(bad_dir, "boom"),
            ])
        except MultiFileEditError:
            rolled_back = True

        assert rolled_back, "Expected MultiFileEditError on directory write"
        assert open(f1, encoding="utf-8").read() == "updated-a", "f1 must be rolled back"
        assert not os.path.exists(f3), "f3 must not remain after rollback"


if __name__ == "__main__":
    test_multifile_edit_commit_and_rollback()
    print("APEX-057 PASS: multifile_edit.py atomic commit and zero-partial-write rollback verified")