"""WHISP-453: std.dedup - content-addressed file deduplicator.

Two layers:

* :class:`DedupStore` - a content-addressed object store.  Objects
  are addressed by their SHA-256 and laid out as
  ``objects/<hh>/<rest>`` under a root directory, written atomically
  (temp file + ``os.replace``), deduplicated on ``put``.
* Tree deduplication (:func:`scan_duplicates` / :func:`dedupe`) -
  finds byte-identical files in a directory tree (size-grouped first,
  then hashed, so unique-size files are never read) and replaces
  duplicates with hardlinks (default), copies, or symlinks to a
  keeper file.  ``dry_run=True`` reports the plan without touching
  anything.  Symlinks are never followed or replaced.

>>> report = scan_duplicates("/data")
... report.groups[0].paths
['docs/a.txt', 'backup/a-copy.txt']
>>> applied = dedupe("/data", dry_run=False)
"""
from __future__ import annotations

import hashlib
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

__all__ = [
    "DedupStore", "DupGroup", "DedupReport", "scan_duplicates", "dedupe",
    "content_hash", "content_hash_file", "DedupError",
]

_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv",
                        "venv", "target", ".dedup-store"})


class DedupError(RuntimeError):
    pass


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash_file(path: Union[str, Path], chunk: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------
# content-addressed store
# --------------------------------------------------------------------------
class DedupStore:
    """SHA-256 addressed blob store under ``<root>/objects/<hh>/<rest>``."""

    def __init__(self, root: Union[str, Path]):
        self._root = Path(root)
        self._objects = self._root / "objects"
        self._objects.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def object_path(self, digest: str) -> Path:
        return self._objects / digest[:2] / digest[2:]

    def has(self, digest: str) -> bool:
        return self.object_path(digest).is_file()

    def put_bytes(self, data: bytes) -> str:
        digest = content_hash(data)
        dest = self.object_path(digest)
        if dest.is_file():
            return digest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / (dest.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return digest

    def put_file(self, path: Union[str, Path]) -> str:
        """Store a file's contents (copies; the source is untouched)."""
        digest = content_hash_file(path)
        dest = self.object_path(digest)
        if dest.is_file():
            return digest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.parent / (dest.name + ".tmp")
        shutil.copyfile(path, tmp)
        os.replace(tmp, dest)
        return digest

    def get_bytes(self, digest: str) -> Optional[bytes]:
        p = self.object_path(digest)
        return p.read_bytes() if p.is_file() else None

    def get_path(self, digest: str) -> Path:
        p = self.object_path(digest)
        if not p.is_file():
            raise DedupError(f"object not found: {digest}")
        return p

    def delete(self, digest: str) -> bool:
        p = self.object_path(digest)
        if p.is_file():
            p.unlink()
            return True
        return False

    def digests(self) -> list:
        out = []
        for sub in sorted(self._objects.iterdir()) if self._objects.is_dir() else []:
            if sub.is_dir():
                for f in sub.iterdir():
                    if f.is_file() and not f.name.endswith(".tmp"):
                        out.append(sub.name + f.name)
        return sorted(out)

    def stats(self) -> dict:
        digests = self.digests()
        total = sum(self.object_path(d).stat().st_size for d in digests)
        return {"objects": len(digests), "total_bytes": total, "root": str(self._root)}

    def verify(self) -> list:
        """Re-hash every object; returns digests whose content mismatches
        their address (corrupt objects). Empty list == store is sound."""
        corrupt = []
        for digest in self.digests():
            if content_hash_file(self.object_path(digest)) != digest:
                corrupt.append(digest)
        return corrupt


# --------------------------------------------------------------------------
# tree scan & dedupe
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DupGroup:
    digest: str
    size: int
    paths: tuple          # relative posix paths, sorted; [0] is the keeper

    @property
    def wasted_bytes(self) -> int:
        return self.size * (len(self.paths) - 1)


@dataclass
class DedupReport:
    groups: list = field(default_factory=list)
    scanned_files: int = 0
    scanned_bytes: int = 0
    skipped_symlinks: int = 0
    actions: list = field(default_factory=list)   # (path, action, keeper)

    @property
    def wasted_bytes(self) -> int:
        return sum(g.wasted_bytes for g in self.groups)

    @property
    def duplicate_files(self) -> int:
        return sum(len(g.paths) - 1 for g in self.groups)


def _walk_files(root: Path) -> tuple:
    found: list = []
    skipped_symlinks = 0
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for child in children:
            if child.name in _SKIP_DIRS and child.is_dir():
                continue
            if child.is_symlink():
                skipped_symlinks += 1
                continue
            if child.is_dir():
                stack.append(child)
            elif child.is_file():
                found.append(child)
    return found, skipped_symlinks


def scan_duplicates(root: Union[str, Path]) -> DedupReport:
    """Find byte-identical file groups under `root` (read-only)."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise DedupError(f"scan root is not a directory: {root_path}")
    files, skipped = _walk_files(root_path)
    report = DedupReport(scanned_files=len(files), skipped_symlinks=skipped)
    report.scanned_bytes = sum(f.stat().st_size for f in files)

    by_size: dict = {}
    for f in files:
        by_size.setdefault(f.stat().st_size, []).append(f)
    groups = []
    for size, members in by_size.items():
        if len(members) < 2:
            continue
        by_hash: dict = {}
        for f in members:
            by_hash.setdefault(content_hash_file(f), []).append(f)
        for digest, dupes in by_hash.items():
            if len(dupes) < 2:
                continue
            rels = tuple(sorted(f.relative_to(root_path).as_posix() for f in dupes))
            groups.append(DupGroup(digest, size, rels))
    groups.sort(key=lambda g: (-g.wasted_bytes, g.paths[0]))
    report.groups = groups
    return report


def dedupe(root: Union[str, Path], dry_run: bool = True,
           mode: str = "hardlink") -> DedupReport:
    """Replace duplicate files with links/copies of the keeper.

    `mode` is "hardlink" (default), "copy", or "symlink".  With
    ``dry_run=True`` (default) nothing on disk changes; the report's
    ``actions`` still list the plan.
    """
    if mode not in ("hardlink", "copy", "symlink"):
        raise DedupError(f"mode must be hardlink/copy/symlink, got {mode!r}")
    root_path = Path(root)
    report = scan_duplicates(root_path)
    for group in report.groups:
        keeper_rel = group.paths[0]
        keeper = root_path / keeper_rel
        for rel in group.paths[1:]:
            target = root_path / rel
            report.actions.append((rel, mode, keeper_rel))
            if dry_run:
                continue
            tmp = target.parent / (target.name + ".dedup-tmp")
            try:
                if mode == "hardlink":
                    os.link(keeper, tmp)
                elif mode == "symlink":
                    os.symlink(keeper, tmp)
                else:
                    shutil.copy2(keeper, tmp)
                os.replace(tmp, target)
            except OSError:
                # cross-device hardlink etc: fall back to a plain copy
                if tmp.exists() or tmp.is_symlink():
                    tmp.unlink()
                shutil.copy2(keeper, target)
    return report
