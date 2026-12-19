"""WHISP-453 acceptance: std.dedup content-addressed deduplicator.

Run: python tests/v02/test_whisp_453_dedup.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.dedup_lib import (  # noqa: E402
    DedupError, DedupStore, content_hash, dedupe, scan_duplicates,
)


def make_tree(root: Path):
    (root / "docs").mkdir(parents=True)
    (root / "backup").mkdir()
    data = b"hello dedup world" * 10
    (root / "docs" / "a.txt").write_bytes(data)
    (root / "backup" / "a-copy.txt").write_bytes(data)
    (root / "docs" / "unique.txt").write_bytes(b"only here")
    (root / "docs" / "empty1").write_bytes(b"")
    (root / "backup" / "empty2").write_bytes(b"")
    same_size_diff = root / "docs" / "samesize.txt"
    same_size_diff.write_bytes(b"hello dedup worle" * 10)  # same size, diff bytes
    return root


def test_store_put_get_dedup():
    with tempfile.TemporaryDirectory() as td:
        store = DedupStore(Path(td) / "cas")
        h1 = store.put_bytes(b"payload")
        h2 = store.put_bytes(b"payload")
        assert h1 == h2 == hashlib.sha256(b"payload").hexdigest()
        assert store.has(h1) and store.get_bytes(h1) == b"payload"
        assert store.object_path(h1).is_file()
        assert store.stats() == {"objects": 1, "total_bytes": 7,
                                 "root": str(Path(td) / "cas")}
        assert store.get_path(h1).read_bytes() == b"payload"
        assert store.get_bytes("0" * 64) is None
        assert store.delete(h1) is True and store.delete(h1) is False
        assert not store.has(h1)


def test_store_put_file_and_verify():
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "src.bin"
        src.write_bytes(b"x" * 100000)
        store = DedupStore(Path(td) / "cas")
        digest = store.put_file(src)
        assert digest == content_hash(b"x" * 100000)
        again = store.put_file(src)
        assert again == digest and store.stats()["objects"] == 1
        assert src.read_bytes() == b"x" * 100000  # source untouched (copy semantics)
        assert store.verify() == []
        # corrupt the object: verify must flag its digest
        obj = store.get_path(digest)
        obj.write_bytes(b"tampered")
        assert store.verify() == [digest]


def test_scan_finds_groups_and_wasted():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        report = scan_duplicates(root)
        assert report.scanned_files == 6
        assert report.duplicate_files == 2  # a.txt copy + one empty
        digests = {g.digest for g in report.groups}
        assert content_hash(b"hello dedup world" * 10) in digests
        assert content_hash(b"") in digests
        by_digest = {g.digest: g for g in report.groups}
        g = by_digest[content_hash(b"hello dedup world" * 10)]
        assert g.paths == ("backup/a-copy.txt", "docs/a.txt"), g.paths
        assert g.wasted_bytes == len(b"hello dedup world" * 10)
        assert report.wasted_bytes == g.wasted_bytes  # empties waste 0
        keeper_paths = {p for grp in report.groups for p in grp.paths}
        assert "docs/unique.txt" not in keeper_paths
        assert "docs/samesize.txt" not in keeper_paths


def test_dry_run_changes_nothing():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        target = root / "docs" / "a.txt"
        before = target.stat()
        report = dedupe(root)  # dry_run default
        assert report.actions, "plan should be recorded"
        after = target.stat()
        assert (after.st_ino, after.st_mtime) == (before.st_ino, before.st_mtime)
        assert not (root / "docs" / "a.txt.dedup-tmp").exists()


def test_hardlink_dedupe_shares_inode():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        keeper = root / "backup" / "a-copy.txt"     # sorted-first path
        dupe = root / "docs" / "a.txt"
        report = dedupe(root, dry_run=False, mode="hardlink")
        assert os.path.samefile(keeper, dupe)
        assert dupe.read_bytes() == b"hello dedup world" * 10
        # unique file untouched (not linked to anything)
        uniq = root / "docs" / "unique.txt"
        assert uniq.read_bytes() == b"only here"
        assert not os.path.samefile(uniq, keeper)
        actions = {a[0]: a for a in report.actions}
        assert actions["docs/a.txt"] == ("docs/a.txt", "hardlink", "backup/a-copy.txt")


def test_copy_mode_independent_files():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        dedupe(root, dry_run=False, mode="copy")
        keeper = root / "backup" / "a-copy.txt"
        dupe = root / "docs" / "a.txt"
        assert dupe.read_bytes() == keeper.read_bytes()
        # copy mode replaces the file (new inode), contents identical
        assert not os.path.samefile(keeper, dupe)


def test_symlink_mode_and_bad_mode():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        probe = Path(td) / "probe-link"
        try:
            os.symlink(root / "docs" / "a.txt", probe)
        except OSError:
            probe = None  # platform forbids symlinks unprivileged
        if probe is not None:
            dedupe(root, dry_run=False, mode="symlink")
            dupe = root / "docs" / "a.txt"
            assert dupe.is_symlink()
            assert dupe.read_bytes() == b"hello dedup world" * 10
    try:
        dedupe(".", mode="teleport")
    except DedupError:
        pass
    else:
        raise AssertionError("expected DedupError for bad mode")


def test_symlinks_in_tree_are_skipped():
    with tempfile.TemporaryDirectory() as td:
        root = make_tree(Path(td))
        link = root / "docs" / "link-to-a.txt"
        try:
            os.symlink(root / "docs" / "a.txt", link)
        except OSError:
            return
        report = dedupe(root, dry_run=False)
        assert report.skipped_symlinks >= 1
        assert link.is_symlink()  # never replaced


def test_scan_missing_root_raises():
    try:
        scan_duplicates("/definitely/not/here-xyz")
    except DedupError:
        pass
    else:
        raise AssertionError("expected DedupError")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-453 PASS: std.dedup ({len(tests)} tests) - CAS store + hardlink dedupe")
    print("WHISP453_DEDUP_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
