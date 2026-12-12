"""APEX-107: Architecture decision records (ADRs) store."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional


@dataclass(frozen=True)
class AdrRecord:
    adr_id: str
    title: str
    status: str  # "proposed" | "accepted" | "superseded"
    context: str
    decision: str
    consequences: str
    superseded_by: Optional[str]
    created_at: str


class AdrStore:
    """SQLite-backed Architecture Decision Records (ADR) store."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS adrs (
                    adr_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    context TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    consequences TEXT NOT NULL,
                    superseded_by TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            con.commit()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def record_adr(
        self,
        adr_id: str,
        title: str,
        context: str,
        decision: str,
        consequences: str,
        status: str = "accepted",
    ) -> AdrRecord:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO adrs (adr_id, title, status, context, decision, consequences, superseded_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (adr_id, title, status, context, decision, consequences, now),
            )
            con.commit()
        return self.get_adr(adr_id)  # type: ignore[return-value]

    def supersede_adr(self, old_id: str, new_id: str) -> AdrRecord:
        with self._connect() as con:
            cur = con.execute(
                "UPDATE adrs SET status = 'superseded', superseded_by = ? WHERE adr_id = ?",
                (new_id, old_id),
            )
            con.commit()
            if cur.rowcount == 0:
                raise KeyError(f"ADR not found: {old_id}")
        return self.get_adr(old_id)  # type: ignore[return-value]

    def get_adr(self, adr_id: str) -> Optional[AdrRecord]:
        with self._connect() as con:
            row = con.execute("SELECT * FROM adrs WHERE adr_id = ?", (adr_id,)).fetchone()
        if not row:
            return None
        return AdrRecord(**dict(row))

    def list_adrs(self, status: Optional[str] = None) -> List[AdrRecord]:
        with self._connect() as con:
            if status:
                rows = con.execute("SELECT * FROM adrs WHERE status = ? ORDER BY created_at ASC", (status,)).fetchall()
            else:
                rows = con.execute("SELECT * FROM adrs ORDER BY created_at ASC").fetchall()
        return [AdrRecord(**dict(r)) for r in rows]
