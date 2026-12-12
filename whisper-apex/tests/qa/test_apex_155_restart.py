"""QA integration test for APEX-155: Interrupt & resume durability."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.memory.conversations import ConversationStore


def test_interrupt_and_resume_durability() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "durable.db")

        # Phase 1: Start task and persist progress before interrupt
        store1 = ConversationStore(db_path)
        store1.create_conversation("run-42", title="Durable Run", metadata={"step": 2})
        store1.append_message("run-42", "user", "Build feature X")
        store1.append_message("run-42", "assistant", "Step 1 complete")
        del store1

        # Phase 2: Resume after simulated restart
        store2 = ConversationStore(db_path)
        msgs_before = store2.get_messages("run-42")
        assert len(msgs_before) == 2
        assert msgs_before[-1].content == "Step 1 complete"

        store2.append_message("run-42", "assistant", "Step 2 complete")
        msgs_after = store2.get_messages("run-42")
        assert [m.content for m in msgs_after] == [
            "Build feature X",
            "Step 1 complete",
            "Step 2 complete",
        ]


if __name__ == "__main__":
    test_interrupt_and_resume_durability()
    print("APEX-155 PASS: interrupt & resume durability verified across restart")