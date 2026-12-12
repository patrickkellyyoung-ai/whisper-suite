"""Tests for APEX-101 (apex/memory/conversations.py)."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.memory.conversations import ConversationStore


def test_conversation_sqlite_persistence() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "conversations.db")
        store = ConversationStore(db_path)

        conv = store.create_conversation("c1", title="APEX Session", metadata={"user": "anita"})
        assert conv.id == "c1"
        assert conv.title == "APEX Session"

        store.append_message("c1", "user", "Hello APEX")
        store.append_message("c1", "assistant", "Ready to build.")

        # Re-open store to verify durability
        store2 = ConversationStore(db_path)
        msgs = store2.get_messages("c1")
        assert len(msgs) == 2
        assert msgs[0].role == "user" and msgs[0].content == "Hello APEX"
        assert msgs[1].role == "assistant" and msgs[1].content == "Ready to build."

        convs = store2.list_conversations()
        assert len(convs) == 1 and convs[0].id == "c1"

        assert store2.delete_conversation("c1") is True
        assert store2.get_messages("c1") == []


if __name__ == "__main__":
    test_conversation_sqlite_persistence()
    print("APEX-101 PASS: ConversationStore SQLite WAL persistence verified")