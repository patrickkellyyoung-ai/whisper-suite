"""APEX-030: filesystem snapshot & rollback.

Records pre-edit snapshots per task and restores original files atomically
on failure. Each recorded path's prior state — content bytes (stored once,
content-addressed by SHA-256 under ``<snapshot_dir>/blobs/``), absence, or
deletion — is captured in a per-task manifest; ``rollback`` then:

* rewrites modified files atomically (temp file in the same directory +
  ``os.replace``, original mode bits restored),
* deletes files that were created after recording (recorded absent),
* recreates files deleted after recording,

and reports exactly what it restored/removed/recreated. ``commit`` drops
the task's blobs. Paths outside the workdir are rejected, so a rollback
can never touch files the task was never allowed to see.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from apex.contracts import ApexError


class RollbackError(ApexError):
    def __init__(self, message: str, code: str = "ROLLBACK_ERROR", cause: str | None = None):
        super().__init__(code=code, message=message, recoverable=True, cause=cause)


@dataclass
class FileRecord:
    rel_path: str
    existed: bool
    sha256: str | None = None
    size: int = 0
    mode: int | None = None


@dataclass
class RollbackReport:
    task_id: str
    restored: list[str] = field(default_factory=list)    # modified -> original bytes
    removed: list[str] = field(default_factory=list)     # created since -> deleted
    recreated: list[str] = field(default_factory=list)   # deleted since -> recreated
    already_ok: list[str] = field(default_factory=list)  # unchanged


class RollbackManager:
    def __init__(self, workdir: str | Path, snapshot_dir: str | Path | None = None):
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = Path(snapshot_dir) if snapshot_dir else self.workdir / ".apex_snapshots"
        self.blob_dir = self.snapshot_dir / "blobs"
        self.task_dir = self.snapshot_dir / "tasks"
        for d in (self.blob_dir, self.task_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._active: dict[str, dict[str, FileRecord]] = {}

    # -- internals ------------------------------------------------------------
    def _resolve(self, path: str | Path) -> tuple[Path, str]:
        p = Path(path)
        if not p.is_absolute():
            p = self.workdir / p
        resolved = p.resolve()
        try:
            rel = resolved.relative_to(self.workdir).as_posix()
        except ValueError:
            raise RollbackError(f"path {path} is outside workdir {self.workdir}",
                                code="PATH_OUTSIDE_WORKDIR") from None
        if rel in ("", "."):
            raise RollbackError("refusing to snapshot the workdir root itself")
        if resolved.is_relative_to(self.snapshot_dir.resolve()):
            raise RollbackError(f"refusing to snapshot the snapshot store: {path}")
        return resolved, rel

    def _blob_path(self, digest: str) -> Path:
        return self.blob_dir / digest[:2] / digest

    def _store_blob(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        blob = self._blob_path(digest)
        if not blob.exists():
            blob.parent.mkdir(parents=True, exist_ok=True)
            tmp = blob.with_suffix(".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, blob)
        return digest

    def _manifest_path(self, task_id: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in str(task_id))
        return self.task_dir / f"{safe}.json"

    def _save_manifest(self, task_id: str, records: dict[str, FileRecord]) -> None:
        payload = {"task_id": task_id, "created_at": time.time(),
                   "files": {rel: vars(r) for rel, r in records.items()}}
        tmp = self._manifest_path(task_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self._manifest_path(task_id))

    def _load_manifest(self, task_id: str) -> dict[str, FileRecord]:
        path = self._manifest_path(task_id)
        if not path.is_file():
            raise RollbackError(f"unknown task {task_id!r}", code="TASK_NOT_FOUND")
        data = json.loads(path.read_text(encoding="utf-8"))
        return {rel: FileRecord(**rec) for rel, rec in data["files"].items()}

    # -- recording -------------------------------------------------------------
    def begin_task(self, task_id: str) -> None:
        if task_id in self._active:
            raise RollbackError(f"task {task_id!r} already active")
        self._active[task_id] = self._load_manifest(task_id) if self._manifest_path(task_id).is_file() else {}
        self._save_manifest(task_id, self._active[task_id])

    def record(self, task_id: str, path: str | Path) -> FileRecord:
        """Snapshot one path's current state (or absence) under ``task_id``."""
        if task_id not in self._active:
            self.begin_task(task_id)
        resolved, rel = self._resolve(path)
        if resolved.is_dir():
            raise RollbackError(f"{path} is a directory; use record_tree")
        if resolved.is_file():
            data = resolved.read_bytes()
            rec = FileRecord(rel, True, self._store_blob(data), len(data),
                             stat.S_IMODE(resolved.stat().st_mode))
        elif resolved.exists():
            raise RollbackError(f"{path} is not a regular file")
        else:
            rec = FileRecord(rel, False)
        self._active[task_id][rel] = rec
        self._save_manifest(task_id, self._active[task_id])
        return rec

    def record_tree(self, task_id: str, rel_dir: str | Path = ".") -> list[FileRecord]:
        """Snapshot every file under a directory (relative to workdir)."""
        if task_id not in self._active:
            self.begin_task(task_id)
        base, _ = self._resolve(rel_dir) if str(rel_dir) not in (".", "") else (self.workdir, ".")
        out = []
        for p in sorted(base.rglob("*")):
            if p.is_file() and not p.resolve().is_relative_to(self.snapshot_dir.resolve()):
                out.append(self.record(task_id, p))
        return out

    # -- rollback / commit -------------------------------------------------------
    @staticmethod
    def _atomic_write(target: Path, data: bytes, mode: int | None) -> None:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".rollback-", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            if mode is not None:
                os.chmod(tmp_name, mode)
            os.replace(tmp_name, target)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def rollback(self, task_id: str) -> RollbackReport:
        records = self._active.pop(task_id, None) or self._load_manifest(task_id)
        report = RollbackReport(task_id=task_id)
        for rel, rec in records.items():
            target = self.workdir / rel
            if not rec.existed:
                if target.is_file() or target.exists():
                    if target.is_dir():
                        shutil.rmtree(target)
                    else:
                        target.unlink()
                    report.removed.append(rel)
                else:
                    report.already_ok.append(rel)
                continue
            blob = self._blob_path(rec.sha256)
            if not blob.is_file():
                raise RollbackError(f"snapshot blob missing for {rel} ({rec.sha256})",
                                    code="BLOB_MISSING")
            data = blob.read_bytes()
            if target.is_file() and target.read_bytes() == data:
                report.already_ok.append(rel)
                continue
            existed_now = target.exists()
            self._atomic_write(target, data, rec.mode)
            (report.restored if existed_now else report.recreated).append(rel)
        return report

    def commit(self, task_id: str) -> None:
        """Accept the task's edits: drop its manifest (blobs GC'd lazily)."""
        self._active.pop(task_id, None)
        manifest = self._manifest_path(task_id)
        if manifest.is_file():
            manifest.unlink()

    def task(self, task_id: str):
        return _TaskContext(self, task_id)


class _TaskContext:
    def __init__(self, manager: RollbackManager, task_id: str):
        self.manager, self.task_id = manager, task_id

    def __enter__(self):
        self.manager.begin_task(self.task_id)
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.manager.rollback(self.task_id)
        else:
            self.manager.commit(self.task_id)
        return False
