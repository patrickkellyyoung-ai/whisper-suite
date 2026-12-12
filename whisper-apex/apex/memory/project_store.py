"""SQLite-backed project knowledge store for Whisper APEX."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional


class ProjectKnowledgeStore:
    """Persistent key-value and tagged knowledge store for a project."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge (
                key TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                content TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()

    def put(
        self,
        key: str,
        content: str,
        category: str = "general",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO knowledge (key, category, content, metadata_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                category = excluded.category,
                content = excluded.content,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (key, category, content, json.dumps(metadata or {}), time.time()),
        )
        self._conn.commit()

    def get(self, key: str) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT key, category, content, metadata_json, updated_at FROM knowledge WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return {
            "key": row[0],
            "category": row[1],
            "content": row[2],
            "metadata": json.loads(row[3]),
            "updated_at": row[4],
        }

    def search(self, query: str, category: Optional[str] = None) -> list[dict[str, Any]]:
        like = f"%{query}%"
        if category:
            rows = self._conn.execute(
                "SELECT key, category, content, metadata_json, updated_at FROM knowledge "
                "WHERE category = ? AND (key LIKE ? OR content LIKE ?) ORDER BY updated_at DESC",
                (category, like, like),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT key, category, content, metadata_json, updated_at FROM knowledge "
                "WHERE key LIKE ? OR content LIKE ? ORDER BY updated_at DESC",
                (like, like),
            ).fetchall()
        return [
            {
                "key": r[0],
                "category": r[1],
                "content": r[2],
                "metadata": json.loads(r[3]),
                "updated_at": r[4],
            }
            for r in rows
        ]

    def delete(self, key: str) -> bool:
        cur = self._conn.execute("DELETE FROM knowledge WHERE key = ?", (key,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_keys(self, category: Optional[str] = None) -> list[str]:
        if category:
            rows = self._conn.execute("SELECT key FROM knowledge WHERE category = ? ORDER BY key", (category,)).fetchall()
        else:
            rows = self._conn.execute("SELECT key FROM knowledge ORDER BY key").fetchall()
        return [r[0] for r in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ProjectKnowledgeStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def main() -> int:
    with ProjectKnowledgeStore() as store:
        store.put("arch/runtime", "Rust atlas_core + Python control plane", category="arch", metadata={"v": 1})
        item = store.get("arch/runtime")
        assert item is not None and item["category"] == "arch"
        hits = store.search("atlas_core")
        assert len(hits) == 1
        assert store.list_keys("arch") == ["arch/runtime"]
        assert store.delete("arch/runtime") is True
        assert store.get("arch/runtime") is None
    print("APEX_106_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
