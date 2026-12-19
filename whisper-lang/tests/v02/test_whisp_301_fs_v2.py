"""WHISP-301 acceptance: atomic writes, globbing & safe error paths (fs v2)."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fs_v2 import copy, glob, mkdir_p, move, size, walk, write_atomic  # noqa: E402


@pytest.fixture()
def tree(tmp_path):
    (tmp_path / "src" / "sub").mkdir(parents=True)
    (tmp_path / "src" / "a.wh").write_text("aaa", encoding="utf-8")
    (tmp_path / "src" / "sub" / "b.wh").write_text("bbbb", encoding="utf-8")
    (tmp_path / "src" / "data.txt").write_text("data!", encoding="utf-8")
    return tmp_path


def test_glob_sorted_and_scoped(tree):
    r = glob("**/*.wh", tree / "src")
    assert r.is_ok() and r.unwrap() == ["a.wh", "sub/b.wh"]
    r2 = glob("*.wh", tree / "src")
    assert r2.unwrap() == ["a.wh"]
    assert glob("../*.wh", tree / "src").is_err()          # escape rejected
    assert glob("/abs/*.wh", tree / "src").is_err()        # absolute rejected
    assert glob("*.wh", tree / "missing").is_err()         # missing root


def test_walk_deterministic_entries(tree):
    r = walk(tree / "src")
    assert r.is_ok()
    entries = r.unwrap()
    assert [e.rel_path for e in entries] == sorted(e.rel_path for e in entries)
    by_rel = {e.rel_path: e for e in entries}
    assert by_rel["sub"].is_dir and by_rel["sub/b.wh"].size == 4
    assert by_rel["a.wh"].size == 3 and not by_rel["a.wh"].is_dir
    assert walk(tree / "missing").is_err()


def test_write_atomic_success_and_failure_preserves_original(tree, monkeypatch):
    target = tree / "src" / "a.wh"
    r = write_atomic(target, "new-content")
    assert r.is_ok() and r.unwrap() == len("new-content")
    assert target.read_text() == "new-content"
    leftovers = [p.name for p in target.parent.iterdir() if p.name.startswith(".atomic-")]
    assert leftovers == []

    def boom_replace(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", boom_replace)
    failed = write_atomic(target, "never lands")
    assert failed.is_err()
    assert target.read_text() == "new-content"  # original untouched
    leftovers = [p.name for p in target.parent.iterdir() if p.name.startswith(".atomic-")]
    assert leftovers == []  # temp cleaned up


def test_copy_move_mkdir_and_size(tree):
    copied = copy(tree / "src" / "a.wh", tree / "copy.wh")
    assert copied.is_ok() and (tree / "copy.wh").read_text() == "aaa"
    assert size(tree / "copy.wh").unwrap() == 3
    assert size(tree / "src").unwrap() == 3 + 4 + 5  # recursive total
    assert size(tree / "missing").is_err()

    moved = move(tree / "copy.wh", tree / "src" / "moved.wh")
    assert moved.is_ok() and not (tree / "copy.wh").exists()
    assert (tree / "src" / "moved.wh").read_text() == "aaa"

    dir_copy = copy(tree / "src", tree / "src2")
    assert dir_copy.is_ok() and (tree / "src2" / "sub" / "b.wh").read_text() == "bbbb"

    deep = mkdir_p(tree / "x" / "y" / "z")
    assert deep.is_ok() and (tree / "x" / "y" / "z").is_dir()
    assert mkdir_p(tree / "x" / "y" / "z").is_ok()  # idempotent

    assert copy(tree / "missing", tree / "dst").is_err()
    assert move(tree / "missing", tree / "dst").is_err()


def test_write_atomic_creates_parent_dirs(tree):
    target = tree / "brand" / "new" / "file.txt"
    r = write_atomic(target, b"\x00\x01\x02")
    assert r.is_ok() and r.unwrap() == 3
    assert target.read_bytes() == b"\x00\x01\x02"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: atomic writes, glob/walk, copy/move/mkdir_p/size all verified with safe errors")
        print("WHISP-301 PASS: std.fs v2 (glob, walk, atomic write, copy, move)")
    raise SystemExit(rc)
