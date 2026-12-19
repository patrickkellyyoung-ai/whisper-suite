import json
import sqlite3
import time
from pathlib import Path


class PersonaMemoryStore:
    """SQLite-backed isolated per-persona memory store with schema migration."""

    SCHEMA_VERSION = 2

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _migrate(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL
                )
                """
            )
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            current_v = row["v"] if row and row["v"] is not None else 0

            if current_v < 1:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS persona_memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        persona_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_persona_mem_pid ON persona_memories(persona_id)"
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?)",
                    (time.time(),),
                )

            if current_v < 2:
                cols = {
                    r["name"]
                    for r in conn.execute("PRAGMA table_info(persona_memories)").fetchall()
                }
                if "importance" not in cols:
                    conn.execute(
                        "ALTER TABLE persona_memories ADD COLUMN importance REAL NOT NULL DEFAULT 0.5"
                    )
                if "tags_json" not in cols:
                    conn.execute(
                        "ALTER TABLE persona_memories ADD COLUMN tags_json TEXT NOT NULL DEFAULT '[]'"
                    )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (2, ?)",
                    (time.time(),),
                )
            conn.commit()
        finally:
            conn.close()

    def get_schema_version(self) -> int:
        conn = self._connect()
        try:
            row = conn.execute("SELECT MAX(version) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row and row["v"] is not None else 0
        finally:
            conn.close()

    def add_memory(
        self,
        persona_id: str,
        content: str,
        importance: float = 0.5,
        tags: list[str] | None = None,
        created_at: float | None = None,
    ) -> int:
        if not persona_id or not content:
            raise ValueError("persona_id and content must be non-empty")
        ts = float(created_at if created_at is not None else time.time())
        imp = max(0.0, min(1.0, float(importance)))
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                INSERT INTO persona_memories (persona_id, content, created_at, importance, tags_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (persona_id, content, ts, imp, json.dumps(tags or [])),
            )
            conn.commit()
            return int(cur.lastrowid)
        finally:
            conn.close()

    def query_memories(
        self,
        persona_id: str,
        search: str | None = None,
        limit: int = 20,
    ) -> list[dict]:
        conn = self._connect()
        try:
            if search:
                rows = conn.execute(
                    """
                    SELECT id, persona_id, content, created_at, importance, tags_json
                    FROM persona_memories
                    WHERE persona_id=? AND content LIKE ?
                    ORDER BY importance DESC, created_at DESC
                    LIMIT ?
                    """,
                    (persona_id, f"%{search}%", limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, persona_id, content, created_at, importance, tags_json
                    FROM persona_memories
                    WHERE persona_id=?
                    ORDER BY importance DESC, created_at DESC
                    LIMIT ?
                    """,
                    (persona_id, limit),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "persona_id": r["persona_id"],
                    "content": r["content"],
                    "created_at": r["created_at"],
                    "importance": r["importance"],
                    "tags": json.loads(r["tags_json"]),
                }
                for r in rows
            ]
        finally:
            conn.close()

    def delete_persona_memories(self, persona_id: str) -> int:
        conn = self._connect()
        try:
            cur = conn.execute("DELETE FROM persona_memories WHERE persona_id=?", (persona_id,))
            conn.commit()
            return cur.rowcount
        finally:
            conn.close()
