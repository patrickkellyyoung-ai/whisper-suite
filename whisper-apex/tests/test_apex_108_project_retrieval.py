"""APEX-108: project context retrieval returns stable refs."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError  # noqa: E402
from apex.memory.project_retrieval import ProjectRetriever  # noqa: E402

TOKEN = "APEX_108_OK"


def test_retrieve_returns_matching_ref() -> None:
    store = ProjectRetriever()
    auth_refs = store.index_text(
        "docs/auth.md",
        "Login uses a session cookie.\n\nTokens expire after one hour.",
    )
    store.index_text("docs/build.md", "The release build writes a wheel into dist.")
    hits = store.retrieve("session cookie")
    assert len(hits) == 1
    assert hits[0]["ref"] in auth_refs
    assert hits[0]["source_id"] == "docs/auth.md"
    assert store.resolve(hits[0]["ref"]) == hits[0]["text"]
    assert "session cookie" in hits[0]["text"].lower()


def test_ranking_prefers_more_term_hits() -> None:
    store = ProjectRetriever()
    store.index_text("a.md", "alpha only")
    store.index_text("b.md", "alpha and beta together")
    hits = store.retrieve("alpha beta")
    assert [hit["source_id"] for hit in hits] == ["b.md", "a.md"]
    assert hits[0]["score"] == 2
    assert hits[1]["score"] == 1


def test_empty_query_and_unknown_ref() -> None:
    store = ProjectRetriever()
    store.index_text("a.md", "hello")
    try:
        store.retrieve("   ")
        raise AssertionError("empty query should fail")
    except ApexError as exc:
        assert exc.code == "malformed"
    try:
        store.resolve("missing-ref")
        raise AssertionError("unknown ref should fail")
    except ApexError as exc:
        assert exc.code == "missing"
    assert store.retrieve("nope") == []


def main() -> int:
    import pytest
    rc = pytest.main([__file__, "-q"])
    if rc != 0:
        print("FAIL retrieval")
        return int(rc) or 1
    print("PASS refs=3")
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
