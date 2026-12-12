"""APEX-104: ranked read-only conversation retrieval and filters."""
from __future__ import annotations

import sqlite3
import sys
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.conversations import ConversationStore  # noqa: E402
from apex.memory.conv_retrieval import ConversationRetriever, RetrievalError  # noqa: E402


@pytest.fixture
def populated_store():
    db = Path(__file__).resolve().parent / f".apex104-{uuid.uuid4().hex}.db"
    store = ConversationStore(str(db))
    store.create_conversation("c1", "Python deployment notes", {"project": "atlas"})
    store.create_conversation("c2", "General kitchen chat", {"project": "home"})
    store.append_message("c1", "user", "How do I deploy a Python service safely?", {"tag": "question"})
    store.append_message("c1", "assistant", "Use pinned dependencies and run the deployment checks.")
    store.append_message("c1", "user", "The Python deployment failed after the config change.")
    store.append_message("c2", "user", "What is a good pasta recipe?")
    conn = sqlite3.connect(db)
    try:
        conn.execute("UPDATE messages SET created_at='2026-01-01T00:00:00Z' WHERE id=1")
        conn.execute("UPDATE messages SET created_at='2026-02-01T00:00:00Z' WHERE id=2")
        conn.execute("UPDATE messages SET created_at='2026-03-01T00:00:00Z' WHERE id=3")
        conn.commit()
    finally:
        conn.close()
    try:
        yield db, store
    finally:
        for path in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
            path.unlink(missing_ok=True)


def test_search_ranks_phrase_relevance_and_returns_source_metadata(populated_store):
    db, _ = populated_store
    retriever = ConversationRetriever(db)
    hits = retriever.search("Python deployment", limit=5)
    assert len(hits) == 3
    assert hits[0].message_id == 3
    assert hits[0].matched_terms == ("python", "deployment")
    assert hits[0].conversation_id == "c1"
    assert hits[0].title == "Python deployment notes"
    assert hits[1].message_id == 1
    assert retriever.search_dicts("Python deployment")[0]["metadata"] == {}


def test_conversation_role_time_and_result_limit_filters(populated_store):
    db, _ = populated_store
    retriever = ConversationRetriever(db)
    hits = retriever.search("Python", conversation_id="c1", roles=["user"],
                            after="2026-02-01T00:00:00Z", before="2026-04-01T00:00:00Z",
                            limit=1)
    assert len(hits) == 1
    assert hits[0].message_id == 3
    assert retriever.search("Python", conversation_id="missing") == []
    assert retriever.search("Pasta", roles=["assistant"]) == []


def test_empty_query_is_safe_and_invalid_arguments_are_rejected(populated_store):
    db, _ = populated_store
    retriever = ConversationRetriever(db)
    assert retriever.search(" !!! ") == []
    with pytest.raises(RetrievalError, match="positive integer"):
        retriever.search("Python", limit=0)
    with pytest.raises(RetrievalError, match="must be text"):
        retriever.search(None)


def test_search_is_read_only_and_sql_like_input_is_parameterized(populated_store):
    db, store = populated_store
    retriever = ConversationRetriever(db)
    assert retriever.search("%' OR 1=1 --") == []
    assert len(store.get_messages("c1")) == 3
    conn = sqlite3.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 2
    finally:
        conn.close()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("APEX-104_CONVERSATION_RETRIEVAL_TESTS_OK")
    raise SystemExit(rc)
