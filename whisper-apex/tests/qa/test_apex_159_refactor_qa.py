"""Behavior-preserving refactoring QA for Whisper APEX."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.context_assembler import ContextAssembler, ContextMessage
from apex.memory.project_store import ProjectKnowledgeStore


def test_refactor_preserves_context_assembler_contract() -> None:
    """Verify ContextAssembler preserves pinned and recent messages identically."""
    asm = ContextAssembler(token_counter=lambda s: len(s.split()))
    msgs = [
        ContextMessage("user", "alpha beta gamma delta"),
        ContextMessage("user", "keep me", pinned=True),
        ContextMessage("assistant", "final"),
    ]
    res = asm.assemble(msgs, max_tokens=4)
    assert [m.content for m in res] == ["keep me", "final"]


def test_refactor_preserves_project_store_crud_contract() -> None:
    """Verify ProjectKnowledgeStore CRUD & search behavior."""
    with ProjectKnowledgeStore() as store:
        store.put("k1", "hello world", category="qa")
        assert store.get("k1")["content"] == "hello world"
        assert len(store.search("hello", category="qa")) == 1
        assert store.delete("k1") is True
        assert store.get("k1") is None


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("APEX_159_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
