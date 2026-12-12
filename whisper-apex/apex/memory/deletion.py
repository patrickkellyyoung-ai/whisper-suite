"""Memory deletion & index purge for Whisper APEX (APEX-105).

Provides atomic SQLite deletion and index purge for conversations, messages,
and associated memory/embedding chunks.
"""

from __future__ import annotations

import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass(frozen=True)
class DeletionResult:
    """Summary of records purged by a deletion operation."""

    conversations_deleted: int
    messages_deleted: int
    chunks_deleted: int
    purged_ids: List[str]


class MemoryDeleter:
    """Atomically deletes conversations and purges associated index chunks."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def delete_conversation(self, conversation_id: str) -> DeletionResult:
        """Delete a single conversation and purge all its messages and index chunks."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            cur_chunks = conn.execute(
                "DELETE FROM memory_chunks WHERE conversation_id = ?",
                (conversation_id,),
            ).rowcount
            cur_msgs = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?",
                (conversation_id,),
            ).rowcount
            cur_convs = conn.execute(
                "DELETE FROM conversations WHERE id = ?",
                (conversation_id,),
            ).rowcount
            conn.commit()
            return DeletionResult(
                conversations_deleted=cur_convs,
                messages_deleted=cur_msgs,
                chunks_deleted=cur_chunks,
                purged_ids=[conversation_id] if cur_convs > 0 else [],
            )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def purge_by_prefix(self, prefix: str) -> DeletionResult:
        """Purge all conversations and index chunks whose ID starts with ``prefix``."""
        like_pat = f"{prefix}%"
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            ids = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM conversations WHERE id LIKE ?",
                    (like_pat,),
                ).fetchall()
            ]
            cur_chunks = conn.execute(
                "DELETE FROM memory_chunks WHERE conversation_id LIKE ?",
                (like_pat,),
            ).rowcount
            cur_msgs = conn.execute(
                "DELETE FROM messages WHERE conversation_id LIKE ?",
                (like_pat,),
            ).rowcount
            cur_convs = conn.execute(
                "DELETE FROM conversations WHERE id LIKE ?",
                (like_pat,),
            ).rowcount
            conn.commit()
            return DeletionResult(
                conversations_deleted=cur_convs,
                messages_deleted=cur_msgs,
                chunks_deleted=cur_chunks,
                purged_ids=ids,
            )
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def vacuum(self) -> None:
        """Reclaim freed SQLite pages on disk."""
        conn = self._connect()
        try:
            conn.execute("VACUUM")
        finally:
            conn.close()


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="apex_deletion_") as tmp:
        db_path = Path(tmp) / "memory.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE conversations (id TEXT PRIMARY KEY, title TEXT);
            CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id TEXT, content TEXT);
            CREATE TABLE memory_chunks (id INTEGER PRIMARY KEY, conversation_id TEXT, chunk TEXT);
            INSERT INTO conversations VALUES ('conv-1', 'Alpha'), ('conv-2', 'Beta');
            INSERT INTO messages (conversation_id, content) VALUES
                ('conv-1', 'hello'), ('conv-1', 'world'), ('conv-2', 'keep me');
            INSERT INTO memory_chunks (conversation_id, chunk) VALUES
                ('conv-1', 'chunk-a'), ('conv-1', 'chunk-b'), ('conv-2', 'chunk-keep');
            """
        )
        conn.commit()
        conn.close()

        deleter = MemoryDeleter(db_path)
        res = deleter.delete_conversation("conv-1")
        assert res.conversations_deleted == 1
        assert res.messages_deleted == 2
        assert res.chunks_deleted == 2
        assert res.purged_ids == ["conv-1"]

        deleter.vacuum()

        conn = sqlite3.connect(db_path)
        try:
            remaining_convs = [r[0] for r in conn.execute("SELECT id FROM conversations").fetchall()]
            remaining_chunks = [r[0] for r in conn.execute("SELECT chunk FROM memory_chunks").fetchall()]
            assert remaining_convs == ["conv-2"]
            assert remaining_chunks == ["chunk-keep"]
        finally:
            conn.close()

    print("APEX-105_DELETION_PASS: conversation and index chunks purged cleanly")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
