"""APEX-097: checkpoint resume engine.

Durable checkpoints for long-running agent tasks: after each step the
engine persists the full task state (canonical JSON + SHA-256 integrity
hash) to SQLite. When a task crashes and is resumed — possibly by a new
process on the same DB file — completed steps are *not* re-executed:
their checkpointed state is restored and execution continues at the
first un-checkpointed step. Corrupt checkpoints (tampered payloads) fail
integrity verification; ``latest_valid`` walks back to the newest
checkpoint that still verifies.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from apex.contracts import ApexError, utc_now


class CheckpointError(ApexError):
    def __init__(self, message: str, code: str = "CHECKPOINT_ERROR", cause: str | None = None):
        super().__init__(code=code, message=message, recoverable=True, cause=cause)


@dataclass
class Checkpoint:
    task_id: str
    step: int
    state: dict[str, Any]
    created_at: str
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


def _canonical(state: dict[str, Any]) -> str:
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def _digest(task_id: str, step: int, state: dict[str, Any], created_at: str) -> str:
    payload = f"{task_id}|{step}|{created_at}|{_canonical(state)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class CheckpointStore:
    """Append-only SQLite checkpoint store with per-row integrity hashes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        with self._lock:
            self._con.execute(
                "CREATE TABLE IF NOT EXISTS checkpoints ("
                " task_id TEXT NOT NULL, step INTEGER NOT NULL,"
                " state_json TEXT NOT NULL, sha256 TEXT NOT NULL,"
                " created_at TEXT NOT NULL,"
                " PRIMARY KEY (task_id, step))")
            self._con.commit()

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def save(self, task_id: str, step: int, state: dict[str, Any]) -> Checkpoint:
        if step < 0:
            raise ValueError("step must be >= 0")
        json.dumps(state, sort_keys=True)  # fail fast on non-serializable state
        now = utc_now()
        digest = _digest(task_id, step, state, now)
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO checkpoints (task_id, step, state_json, sha256, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (task_id, int(step), _canonical(state), digest, now))
            self._con.commit()
        return Checkpoint(task_id, int(step), dict(state), now, digest)

    def _row_to_checkpoint(self, row: sqlite3.Row) -> Checkpoint:
        state = json.loads(row["state_json"])
        expected = _digest(row["task_id"], int(row["step"]), state, row["created_at"])
        if expected != row["sha256"]:
            raise CheckpointError(
                f"checkpoint {row['task_id']}@{row['step']} failed integrity check",
                code="CHECKPOINT_CORRUPT")
        return Checkpoint(row["task_id"], int(row["step"]), state,
                          row["created_at"], row["sha256"])

    def load(self, task_id: str, step: int | None = None) -> Checkpoint | None:
        """Load one step's checkpoint (latest if step omitted); None if absent."""
        with self._lock:
            if step is None:
                row = self._con.execute(
                    "SELECT * FROM checkpoints WHERE task_id = ? ORDER BY step DESC LIMIT 1",
                    (task_id,)).fetchone()
            else:
                row = self._con.execute(
                    "SELECT * FROM checkpoints WHERE task_id = ? AND step = ?",
                    (task_id, int(step))).fetchone()
        return self._row_to_checkpoint(row) if row is not None else None

    def latest_valid(self, task_id: str) -> Checkpoint | None:
        """Newest checkpoint that passes integrity (walks back over corruption)."""
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM checkpoints WHERE task_id = ? ORDER BY step DESC",
                (task_id,)).fetchall()
        for row in rows:
            try:
                return self._row_to_checkpoint(row)
            except CheckpointError:
                continue
        return None

    def steps(self, task_id: str) -> list[int]:
        with self._lock:
            rows = self._con.execute(
                "SELECT step FROM checkpoints WHERE task_id = ? ORDER BY step",
                (task_id,)).fetchall()
        return [int(r["step"]) for r in rows]

    def prune(self, task_id: str, keep_last: int = 1) -> int:
        """Drop all but the newest ``keep_last`` checkpoints; returns count removed."""
        if keep_last < 0:
            raise ValueError("keep_last must be >= 0")
        with self._lock:
            rows = self._con.execute(
                "SELECT step FROM checkpoints WHERE task_id = ? ORDER BY step DESC",
                (task_id,)).fetchall()
            doomed = [int(r["step"]) for r in rows[int(keep_last):]]
            for step in doomed:
                self._con.execute("DELETE FROM checkpoints WHERE task_id = ? AND step = ?",
                                  (task_id, step))
            self._con.commit()
        return len(doomed)


@dataclass
class ResumeReport:
    task_id: str
    executed_steps: list[int] = field(default_factory=list)
    resumed_from_step: int | None = None
    final_state: dict[str, Any] = field(default_factory=dict)


class CheckpointResumeEngine:
    """Runs step functions with checkpoint-after-each-step durability."""

    def __init__(self, store: CheckpointStore):
        self.store = store

    def run(self, task_id: str, steps: list[Callable[[dict[str, Any]], dict[str, Any]]],
            initial_state: dict[str, Any] | None = None) -> ResumeReport:
        """Execute steps, resuming from the latest valid checkpoint if present.

        Step ``i`` runs only if no valid checkpoint for it exists; its
        resulting state is checkpointed before the next step starts. A
        crash mid-step therefore replays at most that one step.
        """
        report = ResumeReport(task_id=task_id)
        state: dict[str, Any] = dict(initial_state or {})
        start = 0
        latest = self.store.latest_valid(task_id)
        if latest is not None:
            state = dict(latest.state)
            start = latest.step + 1
            report.resumed_from_step = latest.step
        for idx in range(start, len(steps)):
            existing = None
            try:
                existing = self.store.load(task_id, idx)
            except CheckpointError:
                existing = None  # corrupt checkpoint for this step: re-execute it
            if existing is not None:
                state = dict(existing.state)
                continue
            state = steps[idx](dict(state))
            if not isinstance(state, dict):
                raise CheckpointError(f"step {idx} returned non-dict state {type(state).__name__}",
                                      code="BAD_STEP_RESULT")
            self.store.save(task_id, idx, state)
            report.executed_steps.append(idx)
        report.final_state = dict(state)
        return report
