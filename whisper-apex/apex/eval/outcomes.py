"""APEX-121: Task outcome recorder.

Records structured outcomes for completed tasks: success/failure, metrics,
artifacts, and links to the policy/prompt versions that produced them.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from apex.contracts import ApexError, utc_now


class OutcomeError(ApexError):
    def __init__(self, code: str, message: str, *, recoverable: bool = True, cause: Optional[str] = None):
        super().__init__(code, message, recoverable=recoverable, cause=cause)


@dataclass(frozen=True)
class TaskOutcome:
    """Immutable record of a single task execution result."""

    task_id: str
    outcome_id: str
    status: str  # "success" | "failure" | "cancelled"
    started_at: str
    finished_at: str
    duration_ms: int
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    prompt_version: Optional[str] = None
    policy_version: Optional[str] = None
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class OutcomeRecorder:
    """Thread-safe SQLite-backed task outcome store."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.executescript(
                """
                CREATE TABLE IF NOT EXISTS outcomes (
                    outcome_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('success','failure','cancelled')),
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    artifacts_json TEXT NOT NULL DEFAULT '[]',
                    prompt_version TEXT,
                    policy_version TEXT,
                    error TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_outcomes_task ON outcomes(task_id);
                CREATE INDEX IF NOT EXISTS idx_outcomes_status ON outcomes(status);
                CREATE INDEX IF NOT EXISTS idx_outcomes_finished ON outcomes(finished_at);
                """
            )
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> "OutcomeRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def record(
        self,
        task_id: str,
        status: str,
        *,
        started_at: Optional[str] = None,
        finished_at: Optional[str] = None,
        duration_ms: int = 0,
        metrics: Optional[dict[str, Any]] = None,
        artifacts: Optional[list[str]] = None,
        prompt_version: Optional[str] = None,
        policy_version: Optional[str] = None,
        error: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> TaskOutcome:
        """Insert a new outcome record and return it."""
        if status not in ("success", "failure", "cancelled"):
            raise OutcomeError("INVALID_STATUS", f"status must be success|failure|cancelled, got {status!r}")
        if not task_id or not task_id.strip():
            raise OutcomeError("INVALID_TASK_ID", "task_id must be non-empty")

        now = utc_now()
        outcome_id = uuid.uuid4().hex
        started = started_at or now
        finished = finished_at or now

        with self._lock:
            self._con.execute(
                """
                INSERT INTO outcomes (
                    outcome_id, task_id, status, started_at, finished_at, duration_ms,
                    metrics_json, artifacts_json, prompt_version, policy_version, error, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    outcome_id,
                    task_id.strip(),
                    status,
                    started,
                    finished,
                    int(duration_ms),
                    json.dumps(metrics or {}),
                    json.dumps(artifacts or []),
                    prompt_version,
                    policy_version,
                    error,
                    json.dumps(metadata or {}),
                ),
            )
            self._con.commit()

        return self.get(outcome_id)

    def get(self, outcome_id: str) -> TaskOutcome:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM outcomes WHERE outcome_id = ?", (outcome_id,)
            ).fetchone()
        if row is None:
            raise OutcomeError("OUTCOME_NOT_FOUND", f"no outcome with id {outcome_id!r}")
        return self._row_to_outcome(row)

    def list_for_task(self, task_id: str) -> list[TaskOutcome]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM outcomes WHERE task_id = ? ORDER BY finished_at", (task_id,)
            ).fetchall()
        return [self._row_to_outcome(r) for r in rows]

    def list_recent(self, limit: int = 50, status: Optional[str] = None) -> list[TaskOutcome]:
        with self._lock:
            if status:
                rows = self._con.execute(
                    "SELECT * FROM outcomes WHERE status = ? ORDER BY finished_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = self._con.execute(
                    "SELECT * FROM outcomes ORDER BY finished_at DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._row_to_outcome(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        """Aggregate statistics across all recorded outcomes."""
        with self._lock:
            total = self._con.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
            by_status = dict(
                self._con.execute(
                    "SELECT status, COUNT(*) FROM outcomes GROUP BY status"
                ).fetchall()
            )
            avg_duration = self._con.execute(
                "SELECT AVG(duration_ms) FROM outcomes WHERE status = 'success'"
            ).fetchone()[0]
        return {
            "total": total,
            "by_status": by_status,
            "avg_success_duration_ms": int(avg_duration) if avg_duration else 0,
        }

    @staticmethod
    def _row_to_outcome(row: sqlite3.Row) -> TaskOutcome:
        return TaskOutcome(
            task_id=row["task_id"],
            outcome_id=row["outcome_id"],
            status=row["status"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            duration_ms=row["duration_ms"],
            metrics=json.loads(row["metrics_json"] or "{}"),
            artifacts=json.loads(row["artifacts_json"] or "[]"),
            prompt_version=row["prompt_version"],
            policy_version=row["policy_version"],
            error=row["error"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )


__all__ = ["TaskOutcome", "OutcomeRecorder", "OutcomeError"]
