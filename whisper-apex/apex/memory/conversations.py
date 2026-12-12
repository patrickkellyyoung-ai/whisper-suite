"""Conversation SQLite persistence for Whisper APEX."""

from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class MessageRecord:
    id: int
    conversation_id: str
    role: str
    content: str
    metadata: Dict[str, Any]
    created_at: str


@dataclass(frozen=True)
class ConversationRecord:
    id: str
    title: str
    metadata: Dict[str, Any]
    created_at: str
    updated_at: str


class ConversationStore:
    """SQLite WAL-backed conversation & message persistence."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _session(self):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            conn = self._connect()
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

        return _ctx()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
                """
            )

    def create_conversation(
        self,
        conv_id: str,
        title: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ConversationRecord:
        meta_json = json.dumps(metadata or {})
        with self._session() as conn:
            conn.execute(
                "INSERT INTO conversations (id, title, metadata_json) VALUES (?, ?, ?)",
                (conv_id, title, meta_json),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id=?", (conv_id,)).fetchone()
        return ConversationRecord(
            id=row["id"],
            title=row["title"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def append_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MessageRecord:
        meta_json = json.dumps(metadata or {})
        with self._session() as conn:
            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, content, metadata_json) VALUES (?, ?, ?, ?)",
                (conv_id, role, content, meta_json),
            )
            conn.execute(
                "UPDATE conversations SET updated_at=strftime('%Y-%m-%dT%H:%M:%fZ', 'now') WHERE id=?",
                (conv_id,),
            )
            row = conn.execute("SELECT * FROM messages WHERE id=?", (cur.lastrowid,)).fetchone()
        return MessageRecord(
            id=int(row["id"]),
            conversation_id=row["conversation_id"],
            role=row["role"],
            content=row["content"],
            metadata=json.loads(row["metadata_json"]),
            created_at=row["created_at"],
        )

    def get_messages(self, conv_id: str, limit: Optional[int] = None) -> List[MessageRecord]:
        sql = "SELECT * FROM messages WHERE conversation_id=? ORDER BY id ASC"
        params: tuple[Any, ...] = (conv_id,)
        if limit is not None:
            sql += " LIMIT ?"
            params = (conv_id, limit)
        with self._session() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            MessageRecord(
                id=int(r["id"]),
                conversation_id=r["conversation_id"],
                role=r["role"],
                content=r["content"],
                metadata=json.loads(r["metadata_json"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def list_conversations(self, limit: int = 50) -> List[ConversationRecord]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            ConversationRecord(
                id=r["id"],
                title=r["title"],
                metadata=json.loads(r["metadata_json"]),
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    def delete_conversation(self, conv_id: str) -> bool:
        with self._session() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id=?", (conv_id,))
            return cur.rowcount > 0
