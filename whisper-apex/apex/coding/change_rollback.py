"""APEX-060: pre-task repository change rollback.

Snapshots the exact byte state of every file in a repository before a
coding task starts, then restores that exact state on failure:
modified files are rewritten atomically from content-addressed blobs,
files created during the task are deleted, files deleted during the task
are recreated, and untouched files are never rewritten (verified by
hash). ``diff`` reports created/modified/deleted sets against the
snapshot without applying anything; ``verify`` proves the tree matches
the snapshot byte-for-byte afterwards.

Built on ``apex.tools.fs_rollback.RollbackManager`` blobs/manifests, plus
a full-tree scan so files created mid-task (which no per-file record
could know about) are still removed.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from apex.tools.fs_rollback import RollbackError, RollbackManager

DEFAULT_EXCLUDES = frozenset({".git", "__pycache__", "node_modules", "venv", ".venv",
                              "target", ".apex_snapshots", ".pytest_cache"})


@dataclass
class ChangeSet:
    created: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.created or self.modified or self.deleted)

    def to_dict(self) -> dict:
        return {"created": self.created, "modified": self.modified,
                "deleted": self.deleted, "clean": self.clean}


class RepoChangeRollback:
    def __init__(self, root: str | Path, snapshot_dir: str | Path | None = None,
                 excluded: frozenset[str] = DEFAULT_EXCLUDES):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.manager = RollbackManager(self.root, snapshot_dir=snapshot_dir)
        self.excluded = excluded
        self._snapshots: dict[str, dict[str, str]] = {}  # task -> {rel: sha256}

    # -- scanning ---------------------------------------------------------------
    def _iter_files(self):
        snap = self.manager.snapshot_dir.resolve()
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(self.root)
            if any(part in self.excluded for part in rel.parts):
                continue
            try:
                if p.resolve().is_relative_to(snap):
                    continue
            except Exception:
                pass
            yield p, rel.as_posix()

    @staticmethod
    def _hash_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    def current_state(self) -> dict[str, str]:
        return {rel: self._hash_file(p) for p, rel in self._iter_files()}

    # -- task lifecycle ------------------------------------------------------------
    def begin_task(self, task_id: str) -> dict[str, str]:
        """Snapshot the whole tree (blobs via RollbackManager) before edits."""
        self.manager.begin_task(task_id)
        self.manager.record_tree(task_id, ".")
        state = self.current_state()
        self._snapshots[task_id] = state
        return dict(state)

    def _snapshot_for(self, task_id: str) -> dict[str, str]:
        if task_id not in self._snapshots:
            # Recover from the manager manifest across instances.
            records = self.manager._load_manifest(task_id)
            self._snapshots[task_id] = {rel: r.sha256 for rel, r in records.items() if r.existed}
        return self._snapshots[task_id]

    def diff(self, task_id: str) -> ChangeSet:
        """Changes since the snapshot, without applying anything."""
        snap = self._snapshot_for(task_id)
        cur = self.current_state()
        return ChangeSet(
            created=sorted(set(cur) - set(snap)),
            modified=sorted(r for r in set(cur) & set(snap) if cur[r] != snap[r]),
            deleted=sorted(set(snap) - set(cur)),
        )

    def verify(self, task_id: str) -> bool:
        """True iff the tree now matches the snapshot byte-for-byte."""
        return self.current_state() == self._snapshot_for(task_id)

    def rollback(self, task_id: str) -> ChangeSet:
        """Restore exact pre-task state; returns what was changed."""
        changes = self.diff(task_id)
        # Restore modified/deleted recorded files from blobs.
        self.manager.rollback(task_id)
        # Remove files created during the task (never recorded).
        for rel in changes.created:
            target = self.root / rel
            if target.is_file():
                target.unlink()
        self._snapshots.pop(task_id, None)
        if not self.verify_after(task_id, changes):
            raise RollbackError(f"rollback of {task_id!r} did not restore exact state",
                                code="ROLLBACK_INCOMPLETE")
        return changes

    def verify_after(self, task_id: str, changes: ChangeSet) -> bool:
        # Post-rollback state must equal the pre-task snapshot: recompute by
        # checking every previously-recorded path is back (diff is clean
        # against a fresh snapshot taken from the restored tree is circular,
        # so verify directly against the blob hashes when available).
        try:
            records = self.manager._load_manifest(task_id)
        except RollbackError:
            return self.manager._manifest_path(task_id).is_file() is False and changes.clean
        cur = self.current_state()
        snap = {rel: r.sha256 for rel, r in records.items() if r.existed}
        return cur == snap

    def discard(self, task_id: str) -> None:
        """Commit: accept edits, drop the snapshot."""
        self._snapshots.pop(task_id, None)
        self.manager.commit(task_id)

    def task(self, task_id: str):
        return _RepoTaskContext(self, task_id)


class _RepoTaskContext:
    def __init__(self, repo: RepoChangeRollback, task_id: str):
        self.repo, self.task_id = repo, task_id

    def __enter__(self):
        self.repo.begin_task(self.task_id)
        return self.repo

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None:
            self.repo.rollback(self.task_id)
        else:
            self.repo.discard(self.task_id)
        return False
