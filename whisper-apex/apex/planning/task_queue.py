"""APEX-081: persistent SQLite task queue.

A WAL-mode SQLite queue storing ownership, status, priority,
prerequisites, and timestamps for every task. Claims are atomic
(``BEGIN IMMEDIATE``): two workers — even in different processes on the
same file — can never claim the same task. A task is claimable only when
all its prerequisites are completed; priority breaks ties (higher first,
then oldest). Failures retry up to ``max_attempts`` and then park in
FAILED. All state survives process restart intact.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from apex.contracts import ApexError, utc_now


class TaskQueueError(ApexError):
    def __init__(self, message: str, code: str = "TASK_QUEUE_ERROR", cause: str | None = None):
        super().__init__(code=code, message=message, recoverable=True, cause=cause)


@dataclass
class Task:
    task_id: str
    title: str
    status: str  # pending | running | completed | failed | cancelled
    owner: str | None = None
    priority: int = 0
    prerequisites: list[str] = field(default_factory=list)
    payload: dict[str, Any] = field(default_factory=dict)
    attempts: int = 0
    max_attempts: int = 3
    result: str | None = None
    error: str | None = None
    created_at: str = ""
    updated_at: str = ""
    started_at: str | None = None
    finished_at: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__}


class PersistentTaskQueue:
    def __init__(self, db_path: str | Path, *,
                 prerequisite_checker: Callable[[Task], bool] | None = None):
        self.db_path = Path(db_path)
        self.prerequisite_checker = prerequisite_checker
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.db_path), check_same_thread=False,
                                    isolation_level=None)  # explicit BEGIN IMMEDIATE
        self._con.row_factory = sqlite3.Row
        with self._lock:
            mode = self._con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise TaskQueueError(f"could not enable WAL mode (got {mode!r})", code="WAL_FAILED")
            self._con.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    owner TEXT,
                    priority INTEGER NOT NULL DEFAULT 0,
                    prerequisites_json TEXT NOT NULL DEFAULT '[]',
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL DEFAULT 3,
                    result TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_status_priority
                    ON tasks(status, priority DESC, created_at);
                """)

    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def journal_mode(self) -> str:
        with self._lock:
            return str(self._con.execute("PRAGMA journal_mode").fetchone()[0])

    # -- helpers ------------------------------------------------------------------
    @staticmethod
    def _row(row: sqlite3.Row) -> Task:
        return Task(task_id=row["task_id"], title=row["title"], status=row["status"],
                    owner=row["owner"], priority=int(row["priority"]),
                    prerequisites=json.loads(row["prerequisites_json"]),
                    payload=json.loads(row["payload_json"]),
                    attempts=int(row["attempts"]), max_attempts=int(row["max_attempts"]),
                    result=row["result"], error=row["error"],
                    created_at=row["created_at"], updated_at=row["updated_at"],
                    started_at=row["started_at"], finished_at=row["finished_at"])

    def _get_locked(self, task_id: str) -> sqlite3.Row:
        row = self._con.execute("SELECT * FROM tasks WHERE task_id = ?", (task_id,)).fetchone()
        if row is None:
            raise TaskQueueError(f"unknown task {task_id!r}", code="TASK_NOT_FOUND")
        return row

    def _would_cycle(self, new_id: str, prereqs: list[str]) -> bool:
        # DFS from each prereq following its own prereqs; reaching new_id = cycle.
        seen: set[str] = set()
        stack = list(prereqs)
        while stack:
            cur = stack.pop()
            if cur == new_id:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            row = self._con.execute("SELECT prerequisites_json FROM tasks WHERE task_id = ?",
                                    (cur,)).fetchone()
            if row is not None:
                stack.extend(json.loads(row["prerequisites_json"]))
        return False

    # -- enqueue / claim --------------------------------------------------------------
    def _completed_locked(self) -> set[str]:
        rows = self._con.execute("SELECT * FROM tasks WHERE status = 'completed'").fetchall()
        return {
            row["task_id"] for row in rows
            if self.prerequisite_checker is None or self.prerequisite_checker(self._row(row))
        }

    def enqueue(self, title: str, *, payload: dict[str, Any] | None = None,
                priority: int = 0, prerequisites: list[str] | None = None,
                max_attempts: int = 3, task_id: str | None = None) -> Task:
        if not str(title).strip():
            raise ValueError("title must be non-empty")
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        prereqs = list(prerequisites or [])
        tid = task_id or uuid.uuid4().hex
        now = utc_now()
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                for pre in prereqs:
                    if self._con.execute("SELECT 1 FROM tasks WHERE task_id = ?",
                                         (pre,)).fetchone() is None:
                        raise TaskQueueError(f"unknown prerequisite {pre!r}",
                                             code="UNKNOWN_PREREQUISITE")
                if self._would_cycle(tid, prereqs):
                    raise TaskQueueError(f"prerequisites of {tid!r} form a cycle", code="PREREQ_CYCLE")
                self._con.execute(
                    "INSERT INTO tasks (task_id, title, status, priority, prerequisites_json,"
                    " payload_json, attempts, max_attempts, created_at, updated_at)"
                    " VALUES (?, ?, 'pending', ?, ?, ?, 0, ?, ?, ?)",
                    (tid, str(title), int(priority), json.dumps(prereqs),
                     json.dumps(payload or {}), int(max_attempts), now, now))
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
        return self.get_task(tid)

    def ready_tasks(self) -> list[Task]:
        """Pending tasks whose prerequisites are all completed, best first."""
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM tasks WHERE status = 'pending'"
                " ORDER BY priority DESC, created_at ASC, task_id ASC").fetchall()
            tasks = [self._row(r) for r in rows]
            completed = self._completed_locked()
        return [t for t in tasks if all(p in completed for p in t.prerequisites)]

    def claim_next(self, worker_id: str) -> Task | None:
        """Atomically claim the best ready task for ``worker_id`` (None if none)."""
        if not str(worker_id).strip():
            raise ValueError("worker_id must be non-empty")
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                rows = self._con.execute(
                    "SELECT * FROM tasks WHERE status = 'pending'"
                    " ORDER BY priority DESC, created_at ASC, task_id ASC").fetchall()
                completed = self._completed_locked()
                chosen = None
                for r in rows:
                    if all(p in completed for p in json.loads(r["prerequisites_json"])):
                        chosen = r
                        break
                if chosen is None:
                    self._con.execute("COMMIT")
                    return None
                now = utc_now()
                self._con.execute(
                    "UPDATE tasks SET status = 'running', owner = ?, attempts = attempts + 1,"
                    " started_at = ?, updated_at = ? WHERE task_id = ?",
                    (worker_id, now, now, chosen["task_id"]))
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
        return self.get_task(chosen["task_id"])

    def claim_task(self, task_id: str, worker_id: str) -> Task:
        """Atomically claim one specific ready task (used by capability assigners)."""
        if not str(worker_id).strip():
            raise ValueError("worker_id must be non-empty")
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                row = self._get_locked(task_id)
                if row["status"] != "pending":
                    raise TaskQueueError(f"task {task_id!r} is {row['status']}, not pending",
                                         code="INVALID_STATE")
                completed = self._completed_locked()
                missing = [p for p in json.loads(row["prerequisites_json"]) if p not in completed]
                if missing:
                    raise TaskQueueError(f"task {task_id!r} blocked by prerequisites {missing}",
                                         code="PREREQUISITES_UNMET")
                now = utc_now()
                self._con.execute(
                    "UPDATE tasks SET status = 'running', owner = ?, attempts = attempts + 1,"
                    " started_at = ?, updated_at = ? WHERE task_id = ?",
                    (worker_id, now, now, task_id))
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
        return self.get_task(task_id)

    def release_stale(self, older_than_seconds: float) -> list[str]:
        """Return running tasks idle longer than the threshold to pending.

        Used by recovery flows after a worker crash: owner cleared, attempt
        count preserved (the attempt already happened), timestamps of the
        last start decide staleness by wall-clock subtraction on ISO strings
        via SQLite ``julianday``. Returns released task ids.
        """
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                from datetime import datetime, timezone
                now_dt = datetime.now(timezone.utc)
                rows = self._con.execute(
                    "SELECT task_id, started_at FROM tasks WHERE status = 'running'"
                    " AND started_at IS NOT NULL").fetchall()
                ids = []
                for r in rows:
                    try:
                        started = datetime.fromisoformat(r["started_at"].replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if started.tzinfo is None:
                        started = started.replace(tzinfo=timezone.utc)
                    if (now_dt - started).total_seconds() > float(older_than_seconds):
                        ids.append(r["task_id"])
                now = utc_now()
                for tid in ids:
                    self._con.execute(
                        "UPDATE tasks SET status = 'pending', owner = NULL, updated_at = ?"
                        " WHERE task_id = ?", (now, tid))
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
        return ids

    # -- lifecycle -----------------------------------------------------------------------
    def complete(self, task_id: str, result: str = "") -> Task:
        return self._finish(task_id, "completed", result=result)

    def fail(self, task_id: str, error: str = "") -> Task:
        """Fail a running task; retry to pending while attempts remain."""
        with self._lock:
            row = self._get_locked(task_id)
            if row["status"] != "running":
                raise TaskQueueError(f"task {task_id!r} is {row['status']}, not running",
                                     code="INVALID_STATE")
            exhausted = int(row["attempts"]) >= int(row["max_attempts"])
            now = utc_now()
            if exhausted:
                self._con.execute(
                    "UPDATE tasks SET status = 'failed', error = ?, finished_at = ?, updated_at = ?"
                    " WHERE task_id = ?", (str(error), now, now, task_id))
            else:
                self._con.execute(
                    "UPDATE tasks SET status = 'pending', owner = NULL, error = ?, updated_at = ?"
                    " WHERE task_id = ?", (str(error), now, task_id))
            self._con.commit()
        return self.get_task(task_id)

    def cancel(self, task_id: str) -> Task:
        with self._lock:
            row = self._get_locked(task_id)
            if row["status"] in ("completed", "failed", "cancelled"):
                raise TaskQueueError(f"task {task_id!r} already {row['status']}",
                                     code="INVALID_STATE")
            now = utc_now()
            self._con.execute(
                "UPDATE tasks SET status = 'cancelled', finished_at = ?, updated_at = ?"
                " WHERE task_id = ?", (now, now, task_id))
            self._con.commit()
        return self.get_task(task_id)

    def _finish(self, task_id: str, status: str, result: str = "") -> Task:
        with self._lock:
            row = self._get_locked(task_id)
            if row["status"] != "running":
                raise TaskQueueError(f"task {task_id!r} is {row['status']}, not running",
                                     code="INVALID_STATE")
            now = utc_now()
            self._con.execute(
                "UPDATE tasks SET status = ?, result = ?, finished_at = ?, updated_at = ?"
                " WHERE task_id = ?", (status, str(result), now, now, task_id))
            self._con.commit()
        return self.get_task(task_id)

    # -- queries ----------------------------------------------------------------------------
    def get_task(self, task_id: str) -> Task:
        with self._lock:
            return self._row(self._get_locked(task_id))

    def list_tasks(self, status: str | None = None) -> list[Task]:
        with self._lock:
            if status is None:
                rows = self._con.execute(
                    "SELECT * FROM tasks ORDER BY created_at, task_id").fetchall()
            else:
                rows = self._con.execute(
                    "SELECT * FROM tasks WHERE status = ? ORDER BY created_at, task_id",
                    (status,)).fetchall()
        return [self._row(r) for r in rows]
