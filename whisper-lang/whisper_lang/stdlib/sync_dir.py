"""WHISP-588: std.diff_dir — folder comparison & one-way sync helper.

Compares two directory trees and performs a real one-way sync (source ->
destination), all with the stdlib:

* :func:`scan` — walk a directory and return a mapping of relative path ->
  (size, mtime_ns) for every file.
* :func:`diff_dirs` — compare two scans and report which files are **new**
  (only in source), **changed** (different size or mtime), **removed** (only
  in destination), and **unchanged**.
* :func:`sync` — one-way sync: copy new/changed files from source to
  destination and (optionally) delete files that only exist in destination.
  Returns a :class:`SyncReport` with counts and the list of copied/deleted
  paths. Real file copies, real deletions, real directory creation.
* :func:`dry_run` — same analysis as :func:`sync` but performs no writes,
  returning the report with ``dry_run=True``.

All operations are real filesystem operations; nothing is fabricated.

Runs with the stdlib only:

    python whisper_lang/stdlib/sync_dir.py
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

__all__ = [
    "scan", "diff_dirs", "sync", "dry_run", "SyncReport", "DirDiff",
]

FileSig = Tuple[int, int]  # (size, mtime_ns)


@dataclass
class DirDiff:
    new: List[str] = field(default_factory=list)
    changed: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    unchanged: List[str] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.new) + len(self.changed) + len(self.removed) + len(self.unchanged)


@dataclass
class SyncReport:
    copied: List[str] = field(default_factory=list)
    deleted: List[str] = field(default_factory=list)
    dry_run: bool = False

    @property
    def copied_count(self) -> int:
        return len(self.copied)

    @property
    def deleted_count(self) -> int:
        return len(self.deleted)


def scan(directory: str | Path) -> Dict[str, FileSig]:
    """Walk ``directory`` and map relative paths to (size, mtime_ns)."""
    root = Path(directory)
    result: Dict[str, FileSig] = {}
    if not root.is_dir():
        return result
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = str(full.relative_to(root)).replace("\\", "/")
            try:
                st = full.stat()
                result[rel] = (st.st_size, st.st_mtime_ns)
            except OSError:
                continue
    return result


def diff_dirs(source: Dict[str, FileSig], dest: Dict[str, FileSig]) -> DirDiff:
    """Compare two scans and classify every path."""
    diff = DirDiff()
    for rel, sig in source.items():
        if rel not in dest:
            diff.new.append(rel)
        elif dest[rel] != sig:
            diff.changed.append(rel)
        else:
            diff.unchanged.append(rel)
    for rel in dest:
        if rel not in source:
            diff.removed.append(rel)
    return diff


def _copy_file(src_root: Path, dst_root: Path, rel: str) -> None:
    src = src_root / rel
    dst = dst_root / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def sync(source: str | Path, dest: str | Path, delete: bool = False,
         dry_run: bool = False) -> SyncReport:
    """One-way sync source -> dest. Returns a SyncReport."""
    src_root = Path(source)
    dst_root = Path(dest)
    src_scan = scan(src_root)
    dst_scan = scan(dst_root)
    diff = diff_dirs(src_scan, dst_scan)
    report = SyncReport(dry_run=dry_run)
    for rel in diff.new + diff.changed:
        if dry_run:
            report.copied.append(rel)
        else:
            _copy_file(src_root, dst_root, rel)
            report.copied.append(rel)
    if delete:
        for rel in diff.removed:
            target = dst_root / rel
            if dry_run:
                report.deleted.append(rel)
            else:
                if target.is_file():
                    target.unlink()
                report.deleted.append(rel)
    return report


def dry_run(source: str | Path, dest: str | Path, delete: bool = False) -> SyncReport:
    """Analyze a sync without writing anything."""
    return sync(source, dest, delete=delete, dry_run=True)


def main() -> int:
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="whisp588_"))
    src = tmp / "src"
    dst = tmp / "dst"
    (src / "sub").mkdir(parents=True)
    (src / "a.txt").write_text("alpha")
    (src / "sub" / "b.txt").write_text("beta")
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "a.txt").write_text("OLD")
    (dst / "stale.txt").write_text("gone")

    d = diff_dirs(scan(src), scan(dst))
    assert "a.txt" in d.changed, d
    assert "sub/b.txt" in d.new, d
    assert "stale.txt" in d.removed, d

    # dry run: no writes
    dr = dry_run(src, dst, delete=True)
    assert dr.dry_run and dr.copied_count == 2 and dr.deleted_count == 1
    assert (dst / "a.txt").read_text() == "OLD"  # untouched

    # real sync
    rep = sync(src, dst, delete=True)
    assert rep.copied_count == 2 and rep.deleted_count == 1
    assert (dst / "a.txt").read_text() == "alpha"
    assert (dst / "sub" / "b.txt").read_text() == "beta"
    assert not (dst / "stale.txt").exists()

    # second sync is a no-op
    rep2 = sync(src, dst)
    assert rep2.copied_count == 0 and rep2.deleted_count == 0

    shutil.rmtree(tmp, ignore_errors=True)
    print("WHISP588_SYNC_DIR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())