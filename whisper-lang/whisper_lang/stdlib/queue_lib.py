"""SQLite-backed local FIFO/priority queue with renewable delivery leases.

Delivery is at least once: handlers must tolerate re-execution after a crash.
Higher integer priorities run first; equal priorities preserve insertion order.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import json
import math
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class QueueError(RuntimeError):
    pass


class LeaseError(QueueError):
    pass


@dataclass(frozen=True)
class Job:
    id: int
    payload: Any
    priority: int
    status: str
    attempts: int
    max_attempts: int
    available_at: float
    lease_token: str | None
    lease_until: float | None
    last_error: str | None


def _duration(value: float, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite duration")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'} and finite")
    return float(value)


class JobQueue:
    def __init__(self, path: str | Path):
        self._lock = threading.RLock()
        self._closed = False
        self._db = sqlite3.connect(str(path), timeout=10, isolation_level=None, check_same_thread=False)
        try:
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS whisper_jobs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload TEXT NOT NULL,
                    priority INTEGER NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('ready','reserved','done','failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    max_attempts INTEGER NOT NULL,
                    available_at REAL NOT NULL,
                    lease_token TEXT,
                    lease_until REAL,
                    last_error TEXT
                );
                CREATE INDEX IF NOT EXISTS whisper_jobs_ready
                    ON whisper_jobs(status, priority DESC, id);
            """)
        except sqlite3.Error:
            self._db.close()
            raise

    def _open(self):
        if self._closed:
            raise QueueError("Queue is closed")

    @contextmanager
    def _transaction(self):
        with self._lock:
            self._open()
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise

    @staticmethod
    def _job(row) -> Job | None:
        if row is None:
            return None
        data = dict(row)
        data["payload"] = json.loads(data["payload"])
        return Job(**data)

    def enqueue(self, payload: Any, *, priority: int = 0, delay: float = 0,
                max_attempts: int = 3) -> int:
        if type(priority) is not int or not -(2 ** 63) <= priority < 2 ** 63:
            raise ValueError("priority must be a signed 64-bit integer")
        if type(max_attempts) is not int or not 1 <= max_attempts < 2 ** 31:
            raise ValueError("max_attempts must be a positive 32-bit integer")
        available_at = time.time() + _duration(delay, "delay")
        encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False)
        with self._transaction():
            cursor = self._db.execute(
                "INSERT INTO whisper_jobs(payload,priority,status,max_attempts,available_at) VALUES(?,?,'ready',?,?)",
                (encoded, priority, max_attempts, available_at),
            )
            return cursor.lastrowid

    def reserve(self, *, lease_seconds: float = 60) -> Job | None:
        duration = _duration(lease_seconds, "lease_seconds", positive=True)
        with self._transaction():
            now = time.time()
            self._db.execute("""
                UPDATE whisper_jobs
                SET status=CASE WHEN attempts>=max_attempts THEN 'failed' ELSE 'ready' END,
                    lease_token=NULL,lease_until=NULL,last_error='delivery lease expired'
                WHERE status='reserved' AND lease_until<=?
            """, (now,))
            row = self._db.execute(
                "SELECT id FROM whisper_jobs WHERE status='ready' AND available_at<=? "
                "ORDER BY priority DESC,id LIMIT 1", (now,),
            ).fetchone()
            if row is None:
                return None
            self._db.execute(
                "UPDATE whisper_jobs SET status='reserved',attempts=attempts+1,lease_token=?,lease_until=? WHERE id=?",
                (uuid.uuid4().hex, now + duration, row["id"]),
            )
            return self._job(self._db.execute("SELECT * FROM whisper_jobs WHERE id=?", (row["id"],)).fetchone())

    @staticmethod
    def _delivery(job: Job):
        if not isinstance(job, Job) or job.status != "reserved" or not job.lease_token:
            raise LeaseError("A reserved Job with a delivery token is required")

    def _owned(self, job: Job):
        self._delivery(job)
        row = self._db.execute(
            "SELECT * FROM whisper_jobs WHERE id=? AND status='reserved' AND lease_token=? AND lease_until>?",
            (job.id, job.lease_token, time.time()),
        ).fetchone()
        if row is None:
            raise LeaseError(f"Job {job.id}: delivery lease is stale, expired or already acknowledged")
        return row

    def ack(self, job: Job) -> None:
        with self._transaction():
            self._owned(job)
            self._db.execute(
                "UPDATE whisper_jobs SET status='done',lease_token=NULL,lease_until=NULL WHERE id=?", (job.id,),
            )

    def nack(self, job: Job, error: str, *, delay: float = 0) -> None:
        duration = _duration(delay, "delay")
        if not isinstance(error, str):
            raise ValueError("error must be an explicit diagnostic string")
        with self._transaction():
            row = self._owned(job)
            status = "failed" if row["attempts"] >= row["max_attempts"] else "ready"
            self._db.execute(
                "UPDATE whisper_jobs SET status=?,available_at=?,last_error=?,lease_token=NULL,lease_until=NULL WHERE id=?",
                (status, time.time() + duration, error, job.id),
            )

    def renew(self, job: Job, *, lease_seconds: float = 60) -> Job:
        duration = _duration(lease_seconds, "lease_seconds", positive=True)
        with self._transaction():
            self._owned(job)
            self._db.execute("UPDATE whisper_jobs SET lease_until=? WHERE id=?", (time.time() + duration, job.id))
            return self._job(self._db.execute("SELECT * FROM whisper_jobs WHERE id=?", (job.id,)).fetchone())

    def retry(self, job_id: int) -> None:
        with self._transaction():
            cursor = self._db.execute(
                "UPDATE whisper_jobs SET status='ready',attempts=0,available_at=?,last_error=NULL "
                "WHERE id=? AND status='failed'", (time.time(), job_id),
            )
            if cursor.rowcount != 1:
                raise QueueError(f"Job {job_id} is absent or not failed")

    def get(self, job_id: int) -> Job | None:
        with self._lock:
            self._open()
            return self._job(self._db.execute("SELECT * FROM whisper_jobs WHERE id=?", (job_id,)).fetchone())

    def counts(self) -> dict[str, int]:
        with self._lock:
            self._open()
            counts = dict.fromkeys(("ready", "reserved", "done", "failed"), 0)
            counts.update({row[0]: row[1] for row in
                           self._db.execute("SELECT status,count(*) FROM whisper_jobs GROUP BY status")})
            return counts

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self):
        self._open()
        return self

    def __exit__(self, *_):
        self.close()


EXPORTS = {"JobQueue": JobQueue, "Job": Job, "QueueError": QueueError, "LeaseError": LeaseError}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_324_queue.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-324 PASS: persistent SQLite FIFO/priority jobs, leases, ack/nack and retries")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
