"""Tests for APEX-029 (apex/tools/fs_dir.py)."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.tools.fs_dir import (
    WorkspaceBoundaryError,
    create_dir,
    glob_search,
    list_dir,
    remove_dir,
    rename_dir,
)


def _assert_raises_boundary(fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except WorkspaceBoundaryError:
        return
    raise AssertionError(f"Expected WorkspaceBoundaryError for {fn.__name__}{args}")


def test_fs_dir_operations_and_boundaries() -> None:
    with tempfile.TemporaryDirectory() as outer:
        ws = os.path.join(outer, "workspace")
        outside = os.path.join(outer, "outside")
        os.makedirs(ws)
        os.makedirs(outside)
        roots = [ws]

        # Authorized operations
        sub = create_dir(os.path.join(ws, "alpha", "beta"), roots)
        assert os.path.isdir(sub)
        with open(os.path.join(sub, "note.txt"), "w", encoding="utf-8") as f:
            f.write("ok")

        assert list_dir(os.path.join(ws, "alpha"), roots) == ["beta"]
        matches = glob_search(ws, "**/*.txt", roots)
        assert len(matches) == 1 and matches[0].endswith("note.txt")

        renamed = rename_dir(sub, os.path.join(ws, "alpha", "gamma"), roots)
        assert os.path.isdir(renamed) and not os.path.exists(sub)

        assert remove_dir(renamed, roots, recursive=True) is True
        assert not os.path.exists(renamed)

        # Boundary enforcement on every operation
        _assert_raises_boundary(list_dir, outside, roots)
        _assert_raises_boundary(glob_search, outside, "*", roots)
        _assert_raises_boundary(create_dir, os.path.join(ws, "..", "outside", "evil"), roots)
        _assert_raises_boundary(rename_dir, os.path.join(ws, "alpha"), os.path.join(outside, "stolen"), roots)
        _assert_raises_boundary(remove_dir, outside, roots)
        _assert_raises_boundary(remove_dir, ws, roots)


if __name__ == "__main__":
    test_fs_dir_operations_and_boundaries()
    print("APEX-029 PASS: fs_dir operations and workspace boundaries verified")