"""QA integration test for APEX-165: Long-running multi-step stability."""

import os
import sys
import tempfile

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_apex")

from apex.coding.multifile_edit import FileEdit, apply_multifile_edits
from apex.memory.conversations import ConversationStore
from apex.memory.semantic_search import SemanticIndex


def test_long_running_multistep_stability() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "stability.db")
        store = ConversationStore(db_path)
        store.create_conversation("stab-1", title="Stability Run")
        idx = SemanticIndex()

        for step in range(25):
            msg = f"Step {step}: verified module_{step}.py"
            store.append_message("stab-1", "assistant", msg)
            idx.add(f"doc-{step}", msg)
            apply_multifile_edits([
                FileEdit(os.path.join(tmpdir, f"module_{step}.py"), f"STEP = {step}\n"),
            ])

        msgs = store.get_messages("stab-1")
        assert len(msgs) == 25
        hits = idx.search("verified module_24.py", top_k=1)
        assert hits[0].id == "doc-24"


if __name__ == "__main__":
    test_long_running_multistep_stability()
    print("APEX-165 PASS: 25-step multi-component stability QA verified")