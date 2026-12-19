"""Whisper stdlib: incremental directory snapshots with verification (WHISP-452).

Backing up a working directory cheaply means not copying bytes you already
have.  This module keeps a content-addressed object store plus one small JSON
manifest per snapshot:

* file contents are stored once, keyed by their SHA-256, so two copies of the
  same file (or a file unchanged since the last snapshot) cost nothing;
* a manifest records, per path, the content hash, size and modification time;
* an incremental snapshot reuses the previous manifest and skips re-reading
  files whose size and mtime are unchanged;
* :func:`verify` re-hashes the stored objects, so silent corruption, missing
  blobs and a truncated store are all detected before a restore is attempted.

Layout
------
::

    <dest>/objects/<sha[:2]>/<sha>          file contents, once each
    <dest>/snapshots/<name>/manifest.json   paths -> hashes for one snapshot

Example
-------
>>> snap = snapshot(src, dest)              # first snapshot
>>> snap.stats.files_added
2
>>> again = snapshot(src, dest)             # nothing changed
>>> again.stats.bytes_written
0
>>> verify(again.path).ok
True
"""

from __future__ import annotations

# Direct execution puts this directory on sys.path, where sibling modules such
# as ``collections.py`` shadow the standard library and break ``json``,
# ``dataclasses`` and friends.
if __name__ == "__main__":
    import os as _guard_os
    import sys as _guard_sys

    _here = _guard_os.path.dirname(_guard_os.path.abspath(__file__))
    _guard_sys.path[:] = [entry for entry in _guard_sys.path
                          if _guard_os.path.abspath(entry or ".") != _here]

import hashlib
import json
import os as _os
import shutil
import sys as _sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PASS_TOKEN",
    "BackupError",
    "FileRecord",
    "SnapshotStats",
    "Snapshot",
    "VerifyReport",
    "snapshot",
    "verify",
    "restore",
    "list_snapshots",
    "EXPORTS",
]

PASS_TOKEN = "WHISP-452 PASS"

CHUNK = 1 << 20
DEFAULT_EXCLUDES = (".git", "__pycache__", ".pytest_cache", "node_modules", "target",
                    ".venv", "venv", "dist", "build", ".fix_backups")


class BackupError(ValueError):
    """Misuse or damage in the snapshot store.

    ``code`` is stable: BAD_ROOT, BAD_DEST, BAD_SNAPSHOT, BAD_MANIFEST,
    HASH_MISMATCH, MISSING_OBJECT, RESTORE_CONFLICT.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass(frozen=True)
class FileRecord:
    """One file's identity inside a snapshot."""

    path: str
    sha256: str
    size: int
    mtime: float

    def to_json(self) -> Dict[str, Any]:
        return {"sha256": self.sha256, "size": self.size, "mtime": self.mtime}

    @classmethod
    def from_json(cls, path: str, data: Mapping[str, Any]) -> "FileRecord":
        try:
            return cls(path, str(data["sha256"]), int(data["size"]), float(data["mtime"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise BackupError("BAD_MANIFEST", f"bad record for {path!r}: {exc}") from exc


@dataclass
class SnapshotStats:
    files_added: int = 0
    files_changed: int = 0
    files_unchanged: int = 0
    bytes_written: int = 0
    bytes_reused: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "files_added": self.files_added,
            "files_changed": self.files_changed,
            "files_unchanged": self.files_unchanged,
            "bytes_written": self.bytes_written,
            "bytes_reused": self.bytes_reused,
        }


@dataclass(frozen=True)
class Snapshot:
    name: str
    path: Path
    manifest: Mapping[str, FileRecord]
    stats: SnapshotStats
    created_at: float

    @property
    def files(self) -> int:
        return len(self.manifest)

    @property
    def total_bytes(self) -> int:
        return sum(record.size for record in self.manifest.values())


@dataclass(frozen=True)
class VerifyReport:
    ok: bool
    checked: int
    missing: Tuple[str, ...] = ()
    corrupt: Tuple[str, ...] = ()
    reason: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "missing": list(self.missing),
            "corrupt": list(self.corrupt),
            "reason": self.reason,
        }


# ------------------------------------------------------------------ hashing
def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            block = stream.read(CHUNK)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _object_path(dest: Path, sha: str) -> Path:
    return dest / "objects" / sha[:2] / sha


def _iter_files(root: Path, excludes: Sequence[str]) -> Iterable[Tuple[Path, str]]:
    for current, dirnames, filenames in _os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in excludes)
        for name in sorted(filenames):
            if name in excludes:
                continue
            full = Path(current) / name
            if full.is_symlink() and not full.exists():
                continue
            yield full, full.relative_to(root).as_posix()


def _write_object(dest: Path, source: Path, sha: str) -> int:
    target = _object_path(dest, sha)
    if target.exists():
        return 0
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=".obj-", dir=str(target.parent))
    written = 0
    try:
        with _os.fdopen(handle, "wb") as out, source.open("rb") as inp:
            while True:
                block = inp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                written += len(block)
            out.flush()
            _os.fsync(out.fileno())
        _os.replace(temporary, target)
    except BaseException:
        try:
            _os.unlink(temporary)
        except OSError:
            pass
        raise
    return written


def _load_manifest(snapshot_dir: Path) -> Dict[str, FileRecord]:
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file():
        raise BackupError("BAD_SNAPSHOT", f"no manifest in {snapshot_dir}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BackupError("BAD_MANIFEST", f"cannot read {manifest_path}: {exc}") from exc
    files = payload.get("files")
    if not isinstance(files, dict):
        raise BackupError("BAD_MANIFEST", "manifest has no files map")
    return {path: FileRecord.from_json(path, data) for path, data in files.items()}


# ------------------------------------------------------------------ snapshot
def snapshot(
    root: Path | str,
    dest: Path | str,
    *,
    name: Optional[str] = None,
    base: Optional[Path | str] = None,
    excludes: Sequence[str] = DEFAULT_EXCLUDES,
    clock: Optional[float] = None,
) -> Snapshot:
    """Store a (possibly incremental) snapshot of ``root`` under ``dest``.

    ``base`` points at a previous snapshot directory; files whose size and
    mtime match a base record reuse that record without being re-read.
    """
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        raise BackupError("BAD_ROOT", f"not a directory: {root}")
    dest_path = Path(dest).resolve()
    try:
        dest_path.relative_to(root_path)
    except ValueError:
        pass
    else:
        raise BackupError("BAD_DEST", "the snapshot destination must live outside the source tree")

    base_manifest: Mapping[str, FileRecord] = {}
    if base is not None:
        base_dir = Path(base).resolve()
        if not base_dir.is_dir():
            raise BackupError("BAD_SNAPSHOT", f"base snapshot missing: {base}")
        base_manifest = _load_manifest(base_dir)

    stamp = clock if clock is not None else time.time()
    stamp_text = time.strftime("%Y%m%d-%H%M%S", time.localtime(stamp))
    label = name or f"{stamp_text}-{int(stamp * 1000) % 1000:03d}"
    snapshot_dir = dest_path / "snapshots" / label
    if snapshot_dir.exists():
        raise BackupError("BAD_SNAPSHOT", f"snapshot already exists: {label}")

    files: Dict[str, FileRecord] = {}
    stats = SnapshotStats()
    for source, relative in _iter_files(root_path, excludes):
        stat = source.stat()
        previous = base_manifest.get(relative)
        if previous is not None and previous.size == stat.st_size and abs(
            previous.mtime - stat.st_mtime
        ) < 1e-6 and _object_path(dest_path, previous.sha256).exists():
            files[relative] = FileRecord(relative, previous.sha256, stat.st_size, stat.st_mtime)
            stats.files_unchanged += 1
            stats.bytes_reused += stat.st_size
            continue
        sha = _hash_file(source)
        written = _write_object(dest_path, source, sha)
        files[relative] = FileRecord(relative, sha, stat.st_size, stat.st_mtime)
        if written:
            stats.bytes_written += written
        else:
            stats.bytes_reused += stat.st_size
        if previous is None:
            stats.files_added += 1
        else:
            stats.files_changed += 1

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "name": label,
        "created_at": stamp,
        "root": str(root_path),
        "files": {path: record.to_json() for path, record in sorted(files.items())},
        "stats": stats.as_dict(),
    }
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    return Snapshot(label, snapshot_dir, files, stats, stamp)


def list_snapshots(dest: Path | str) -> List[str]:
    """Names of the snapshots stored under ``dest``, oldest first."""
    base = Path(dest) / "snapshots"
    if not base.is_dir():
        return []
    names = [entry.name for entry in base.iterdir() if (entry / "manifest.json").is_file()]
    return sorted(names)


def verify(snapshot_dir: Path | str, *, deep: bool = True) -> VerifyReport:
    """Check that every referenced object is present and hashes correctly."""
    directory = Path(snapshot_dir)
    manifest = _load_manifest(directory)
    if not deep:
        checked = sum(1 for record in manifest.values()
                      if _object_path(directory.parent.parent, record.sha256).exists())
        missing = tuple(sorted(path for path, record in manifest.items()
                               if not _object_path(directory.parent.parent, record.sha256).exists()))
        return VerifyReport(not missing, checked, missing=missing,
                            reason="" if not missing else "missing objects")
    dest = directory.parent.parent
    missing: List[str] = []
    corrupt: List[str] = []
    checked = 0
    for path, record in sorted(manifest.items()):
        blob = _object_path(dest, record.sha256)
        if not blob.is_file():
            missing.append(path)
            continue
        checked += 1
        if _hash_file(blob) != record.sha256:
            corrupt.append(path)
    ok = not missing and not corrupt
    reason = ""
    if missing:
        reason = f"{len(missing)} object(s) missing"
    elif corrupt:
        reason = f"{len(corrupt)} object(s) corrupt"
    return VerifyReport(ok, checked, tuple(missing), tuple(corrupt), reason)


def restore(
    snapshot_dir: Path | str,
    target: Path | str,
    *,
    overwrite: bool = False,
    verify_first: bool = True,
) -> List[str]:
    """Write a snapshot back out; returns the restored relative paths."""
    directory = Path(snapshot_dir)
    manifest = _load_manifest(directory)
    if verify_first:
        report = verify(directory)
        if not report.ok:
            raise BackupError("HASH_MISMATCH", f"snapshot failed verification: {report.reason}")
    dest = Path(target)
    if dest.exists() and not dest.is_dir():
        raise BackupError("RESTORE_CONFLICT", f"target is not a directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    store = directory.parent.parent
    restored: List[str] = []
    for path, record in sorted(manifest.items()):
        out = dest / path
        if out.exists():
            if not overwrite:
                raise BackupError("RESTORE_CONFLICT", f"file exists: {path}")
            if out.is_dir():
                raise BackupError("RESTORE_CONFLICT", f"path is a directory: {path}")
        blob = _object_path(store, record.sha256)
        if not blob.is_file():
            raise BackupError("MISSING_OBJECT", f"object {record.sha256} missing")
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(blob, out)
        restored.append(path)
    return restored


EXPORTS: Dict[str, Any] = {
    "snapshot": snapshot,
    "verify": verify,
    "restore": restore,
    "list_snapshots": list_snapshots,
    "Snapshot": Snapshot,
    "VerifyReport": VerifyReport,
    "BackupError": BackupError,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Demo: snapshot a tree twice, verify it and restore it."""
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace) / "project"
        dest = Path(workspace) / "backups"
        root.mkdir()
        (root / "app.wh").write_text('fn main():\n    print("hi")\n', encoding="utf-8")
        (root / "README.md").write_text("# demo\n", encoding="utf-8")
        (root / "docs").mkdir()
        (root / "docs" / "notes.txt").write_text("first\n", encoding="utf-8")

        first = snapshot(root, dest, name="v1", clock=1_700_000_000.0)
        print("v1 files:", first.files, "bytes written:", first.stats.bytes_written)

        second = snapshot(root, dest, name="v2", base=first.path, clock=1_700_000_100.0)
        print("v2 unchanged:", second.stats.files_unchanged,
              "bytes written:", second.stats.bytes_written)

        (root / "docs" / "notes.txt").write_text("second\n", encoding="utf-8")
        third = snapshot(root, dest, name="v3", base=second.path, clock=1_700_000_200.0)
        print("v3 changed:", third.stats.files_changed,
              "bytes written:", third.stats.bytes_written)

        report = verify(third.path)
        print("verify:", report.as_dict())
        print("snapshots:", list_snapshots(dest))

        restored = Path(workspace) / "restored"
        paths = restore(third.path, restored)
        print("restored:", paths)
        print("content matches:",
              (restored / "docs" / "notes.txt").read_text(encoding="utf-8") == "second\n")

        assert first.stats.files_added == 3
        assert second.stats.bytes_written == 0
        assert third.stats.files_changed == 1
        assert report.ok and len(paths) == 3
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
