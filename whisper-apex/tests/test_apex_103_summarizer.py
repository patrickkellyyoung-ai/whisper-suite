"""Acceptance test for APEX-103: Task-preserving conversation summarization."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from apex.memory.summarizer import ConversationMessage, TaskPreservingSummarizer  # noqa: E402


def test_task_preserving_summarizer_retains_goal_decisions_files_and_recent() -> None:
    msgs = [
        ConversationMessage("user", "Build a SQLite-backed registry in apex/memory/store.py"),
        ConversationMessage("assistant", "We decided to use WAL mode for concurrent reads."),
        ConversationMessage("user", "Should we also index timestamps?"),
        ConversationMessage("assistant", "Yes, we will use an index on created_at in store.py."),
        ConversationMessage("user", "Now add unit tests in tests/test_store.py."),
        ConversationMessage("assistant", "Added tests/test_store.py and verified 3/3 pass."),
    ]

    summarizer = TaskPreservingSummarizer(keep_recent=2, max_summary_chars=1500)
    res = summarizer.summarize(msgs)

    assert res.dropped_turn_count == 4
    assert len(res.recent_turns) == 2
    assert res.recent_turns[0].content.startswith("Now add unit tests")
    assert "SQLite-backed registry" in res.goal
    assert any("WAL mode" in d for d in res.decisions)
    assert any("store.py" in f for f in res.file_refs)
    assert any("timestamps?" in q for q in res.open_questions)
    assert len(res.summary_text) <= 1500


if __name__ == "__main__":
    test_task_preserving_summarizer_retains_goal_decisions_files_and_recent()
    print("APEX-103 PASS: task-preserving conversation summarization verified.")
