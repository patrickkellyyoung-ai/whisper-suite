"""SQLite routing audit trail (APEX-025).

Every routing decision is one row: provider, model, reason, whether it was
a fallback, latency, and cost. History is read back from the database after
the writer is closed, so a finished task can be reconstructed.
"""
from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from apex.contracts import utc_now


class AuditError(ValueError):
    pass


class RoutingAudit:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS routing_decisions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                reason TEXT NOT NULL,
                fallback INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                cost REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def record(
        self,
        task_id: str,
        *,
        provider: str,
        model: str,
        reason: str,
        fallback: bool = False,
        latency_ms: float = 0.0,
        cost: float = 0.0,
    ) -> int:
        if not str(task_id).strip():
            raise AuditError("task_id is required")
        if not str(provider).strip() or not str(model).strip():
            raise AuditError("provider and model are required")
        if not str(reason).strip():
            raise AuditError("reason is required")
        if latency_ms < 0 or cost < 0:
            raise AuditError("latency_ms and cost must be >= 0")
        cur = self._conn.execute(
            """
            INSERT INTO routing_decisions
                (task_id, provider, model, reason, fallback, latency_ms, cost, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (task_id.strip(), provider.strip(), model.strip(), reason.strip(),
             1 if fallback else 0, float(latency_ms), float(cost), utc_now()),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def history(self, task_id: str) -> list[dict]:
        if not str(task_id).strip():
            raise AuditError("task_id is required")
        rows = self._conn.execute(
            """
            SELECT task_id, provider, model, reason, fallback, latency_ms, cost, created_at
            FROM routing_decisions
            WHERE task_id = ?
            ORDER BY id ASC
            """,
            (task_id.strip(),),
        ).fetchall()
        return [
            {
                "task_id": row["task_id"],
                "provider": row["provider"],
                "model": row["model"],
                "reason": row["reason"],
                "fallback": bool(row["fallback"]),
                "latency_ms": row["latency_ms"],
                "cost": row["cost"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]


def _self_test() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "routing.db"
        audit = RoutingAudit(path)
        audit.record("task-9", provider="atlas", model="local", reason="preferred",
                     latency_ms=12.5, cost=0.0)
        audit.record("task-9", provider="openai", model="cloud", reason="local timeout",
                     fallback=True, latency_ms=40.0, cost=0.02)
        audit.record("task-other", provider="atlas", model="local", reason="other",
                     latency_ms=1.0, cost=0.0)
        audit.close()
        reopened = RoutingAudit(path)
        rows = reopened.history("task-9")
        reopened.close()
        assert len(rows) == 2
        assert rows[0]["provider"] == "atlas" and rows[0]["fallback"] is False
        assert rows[1]["provider"] == "openai" and rows[1]["fallback"] is True
        assert rows[1]["reason"] == "local timeout"
        assert abs(rows[1]["cost"] - 0.02) < 1e-9
    try:
        RoutingAudit(":memory:").record(" ", provider="a", model="b", reason="c")
        raise AssertionError("blank task id must fail")
    except AuditError:
        pass
    print("APEX_025_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("audit_trail.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
