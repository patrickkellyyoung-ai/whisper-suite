"""Immutable content-addressed artifact handoffs, scoped to an authorized workspace.

An artifact is snapshotted once into SQLite; handoff messages carry references,
not copied payloads. Later source edits/deletion do not change the registered
version. Agent identities must come from the trusted orchestration layer; this
registry enforces recipient grants, not authentication of caller-supplied names.
"""
from __future__ import annotations

import hashlib
import sqlite3
import sys
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, utc_now
from apex.tools.fs_read import read_file, workspace_root

KINDS = ("patch", "log", "screenshot", "test_report")


class ArtifactError(ApexError):
    def __init__(self, code: str, message: str):
        super().__init__(code, message)


@dataclass(frozen=True)
class ArtifactRef:
    id: str
    sha256: str
    size: int
    kind: str
    owner: str
    task_id: str
    filename: str
    created_at: str


@dataclass(frozen=True)
class ReceivedArtifact:
    reference: ArtifactRef
    content: bytes


def _name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ArtifactError("INVALID_INPUT", f"{name} must be a nonempty string")


class ArtifactRegistry:
    def __init__(self, db_path: str | Path, workspace: str | Path,
                 *, max_artifact_bytes: int = 8 * 1024 ** 2):
        if (isinstance(max_artifact_bytes, bool) or not isinstance(max_artifact_bytes, int)
                or max_artifact_bytes < 1):
            raise ArtifactError("INVALID_INPUT", "max_artifact_bytes must be a positive integer")
        self.workspace = workspace_root(workspace)
        self.max_artifact_bytes = max_artifact_bytes
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._con.execute("PRAGMA foreign_keys=ON")
        with self._con:
            self._con.executescript("""
                CREATE TABLE IF NOT EXISTS artifact_blobs (
                    sha256 TEXT PRIMARY KEY, data BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifact_refs (
                    id TEXT PRIMARY KEY,
                    sha256 TEXT NOT NULL REFERENCES artifact_blobs(sha256),
                    size INTEGER NOT NULL CHECK(size >= 0),
                    kind TEXT NOT NULL, owner TEXT NOT NULL,
                    task_id TEXT NOT NULL, filename TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifact_recipients (
                    artifact_id TEXT NOT NULL REFERENCES artifact_refs(id),
                    agent TEXT NOT NULL,
                    PRIMARY KEY(artifact_id, agent)
                );
                CREATE TABLE IF NOT EXISTS artifact_handoffs (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    artifact_id TEXT NOT NULL REFERENCES artifact_refs(id),
                    sender TEXT NOT NULL, recipient TEXT NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(artifact_id, sender, recipient)
                );
            """)

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> "ArtifactRegistry":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    @staticmethod
    def _ref(row: sqlite3.Row) -> ArtifactRef:
        return ArtifactRef(**{key: row[key] for key in ArtifactRef.__dataclass_fields__})

    def _authorized(self, artifact_id: str, agent: str) -> ArtifactRef:
        _name("artifact_id", artifact_id)
        _name("agent", agent)
        row = self._con.execute("SELECT * FROM artifact_refs WHERE id=?", (artifact_id,)).fetchone()
        if row is None:
            raise ArtifactError("NOT_FOUND", f"unknown artifact: {artifact_id}")
        grant = self._con.execute(
            "SELECT 1 FROM artifact_recipients WHERE artifact_id=? AND agent=?",
            (artifact_id, agent),
        ).fetchone()
        if row["owner"] != agent and grant is None:
            raise ArtifactError("FORBIDDEN", "agent has no artifact handoff grant")
        return self._ref(row)

    def register(
        self, path: str | Path, *, owner: str, task_id: str, kind: str,
        recipients: Sequence[str] = (),
    ) -> ArtifactRef:
        _name("owner", owner)
        _name("task_id", task_id)
        if kind not in KINDS:
            raise ArtifactError("INVALID_INPUT", f"kind must be one of {KINDS}")
        if isinstance(recipients, str):
            raise ArtifactError("INVALID_INPUT", "recipients must be a sequence of agent names")
        for recipient in recipients:
            _name("recipient", recipient)
        result = read_file(self.workspace, path, max_bytes=self.max_artifact_bytes,
                           allow_truncate=False, force_binary=True)
        content = result.data
        digest = hashlib.sha256(content).hexdigest()
        reference = ArtifactRef(
            uuid.uuid4().hex, digest, len(content), kind, owner, task_id,
            Path(result.path).name, utc_now(),
        )
        with self._lock, self._con:
            self._con.execute(
                "INSERT OR IGNORE INTO artifact_blobs(sha256,data) VALUES (?,?)", (digest, content)
            )
            stored = self._con.execute(
                "SELECT data FROM artifact_blobs WHERE sha256=?", (digest,)
            ).fetchone()
            if bytes(stored["data"]) != content:
                raise ArtifactError("INTEGRITY", "stored content-addressed artifact is corrupted")
            self._con.execute(
                "INSERT INTO artifact_refs(id,sha256,size,kind,owner,task_id,filename,created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (reference.id, reference.sha256, reference.size, reference.kind,
                 reference.owner, reference.task_id, reference.filename, reference.created_at),
            )
            for recipient in set(recipients):
                self._grant(reference.id, owner, recipient)
        return reference

    def _grant(self, artifact_id: str, sender: str, recipient: str) -> None:
        self._con.execute(
            "INSERT OR IGNORE INTO artifact_recipients(artifact_id,agent) VALUES (?,?)",
            (artifact_id, recipient),
        )
        self._con.execute(
            "INSERT OR IGNORE INTO artifact_handoffs(artifact_id,sender,recipient,created_at)"
            " VALUES (?,?,?,?)", (artifact_id, sender, recipient, utc_now()),
        )

    def handoff(self, artifact_id: str, *, sender: str, recipient: str) -> ArtifactRef:
        _name("recipient", recipient)
        with self._lock, self._con:
            reference = self._authorized(artifact_id, sender)
            self._grant(artifact_id, sender, recipient)
            return reference

    def get_ref(self, artifact_id: str, *, agent: str) -> ArtifactRef:
        with self._lock:
            return self._authorized(artifact_id, agent)

    def receive(self, artifact_id: str, *, agent: str,
                expected_sha256: str | None = None) -> ReceivedArtifact:
        with self._lock:
            reference = self._authorized(artifact_id, agent)
            if expected_sha256 is not None and expected_sha256 != reference.sha256:
                raise ArtifactError("INTEGRITY", "handoff reference does not match expected content hash")
            row = self._con.execute(
                "SELECT data FROM artifact_blobs WHERE sha256=?", (reference.sha256,)
            ).fetchone()
            if row is None:
                raise ArtifactError("INTEGRITY", "registered artifact payload is missing")
            content = bytes(row["data"])
            if len(content) != reference.size or hashlib.sha256(content).hexdigest() != reference.sha256:
                raise ArtifactError("INTEGRITY", "registered artifact content hash or size mismatch")
            return ReceivedArtifact(reference, content)

    def list_for(self, agent: str, *, task_id: str | None = None) -> tuple[ArtifactRef, ...]:
        _name("agent", agent)
        if task_id is not None:
            _name("task_id", task_id)
        with self._lock:
            rows = self._con.execute(
                "SELECT DISTINCT r.* FROM artifact_refs r"
                " LEFT JOIN artifact_recipients g ON g.artifact_id=r.id"
                " WHERE (r.owner=? OR g.agent=?) AND (? IS NULL OR r.task_id=?)"
                " ORDER BY r.created_at,r.id",
                (agent, agent, task_id, task_id),
            ).fetchall()
            return tuple(self._ref(row) for row in rows)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_apex_087_artifacts.py"), "-q"])
    if result == 0:
        print("APEX_087_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
