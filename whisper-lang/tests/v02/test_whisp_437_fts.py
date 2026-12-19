"""WHISP-437 acceptance: std.fts SQLite FTS5 full-text engine.

Run: python tests/v02/test_whisp_437_fts.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fts_lib import FullTextIndex, FtsError  # noqa: E402


def seeded(idx: FullTextIndex) -> FullTextIndex:
    idx.put("deque", {"title": "Deque notes",
                      "body": "append and popleft on collections.deque are O(1)"})
    idx.put("list", {"title": "List costs",
                     "body": "list append is O(1) amortized but insert at front is O(n)"})
    idx.put("dict", {"title": "Dict hashing",
                     "body": "dictionary lookup is O(1) average case for hashable keys"})
    idx.put("stack", {"title": "Stack patterns",
                      "body": "a stack LIFO structure built on a list append and pop"})
    return idx


def test_search_ranks_best_first():
    with FullTextIndex() as idx:
        seeded(idx)
        hits = idx.search("append")
        assert [h.id for h in hits], "expected matches"
        assert hits[0].id in ("deque", "list", "stack")
        ranks = [h.rank for h in hits]
        assert ranks == sorted(ranks)
        assert hits[0].doc["title"]


def test_phrase_and_column_filter():
    with FullTextIndex() as idx:
        seeded(idx)
        hits = idx.search('"append is"')
        assert [h.id for h in hits] == ["list"], hits
        hits = idx.search("title:deque")
        assert [h.id for h in hits] == ["deque"]
        hits = idx.search("append OR hashing")
        assert {h.id for h in hits} >= {"dict", "deque"}


def test_snippet_marks_matches():
    with FullTextIndex() as idx:
        seeded(idx)
        hits = idx.search("amortized", snippet_col=1)  # snippet from body column
        assert hits and hits[0].id == "list"
        assert "<mark>amortized</mark>" in hits[0].snippet or \
            "<mark>" in hits[0].snippet, hits[0].snippet


def test_simple_query_escapes_user_text():
    with FullTextIndex() as idx:
        seeded(idx)
        hits = idx.search_text("O(1) amortized!")
        assert hits and hits[0].id == "list"
        # injection-shaped input is treated as literal terms, not syntax
        hits = idx.search_text('"; DROP TABLE docs; --')
        assert hits == []
        assert len(idx) == 4  # table intact
        try:
            idx.search_text("!!! ???")
        except FtsError:
            pass
        else:
            raise AssertionError("expected FtsError for termless query")


def test_bad_fts_query_raises_ftserror():
    with FullTextIndex() as idx:
        seeded(idx)
        for bad in ('"unterminated', "NEAR(", "AND AND", "title::x"):
            try:
                idx.search(bad)
            except FtsError:
                pass
            else:
                raise AssertionError(f"expected FtsError for query {bad!r}")


def test_put_update_delete_maintain_index():
    with FullTextIndex() as idx:
        seeded(idx)
        idx.put("list", {"title": "List costs", "body": "completely rewritten topic"})
        assert idx.search("amortized") == []
        assert [h.id for h in idx.search("rewritten")] == ["list"]
        assert idx.delete("list") is True and idx.delete("list") is False
        assert idx.search("rewritten") == [] and len(idx) == 3
        assert "deque" in idx and idx.get("deque")["title"] == "Deque notes"
        assert idx.get("ghost") is None


def test_limit_and_empty_index():
    with FullTextIndex() as idx:
        assert idx.search("anything") == []
        seeded(idx)
        assert len(idx.search("append", limit=1)) == 1
        assert idx.search("nomatchterm") == []


def test_validation():
    with FullTextIndex() as idx:
        for fn in (
            lambda: idx.put("", {"title": "x"}),
            lambda: idx.put("x", {"unknown_col": "v"}),
            lambda: idx.put("x", "not-a-dict"),
            lambda: idx.search("x", limit=0),
            lambda: idx.search("x", snippet_col=9),
            lambda: FullTextIndex(columns=("bad-name",)),
            lambda: FullTextIndex(columns=()),
            lambda: FullTextIndex(columns=("doc_id",)),
        ):
            try:
                fn()
            except (FtsError, ValueError):
                pass
            else:
                raise AssertionError("expected FtsError/ValueError")


def test_custom_columns_and_persistence():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "fts.db"
        with FullTextIndex(path, columns=("heading", "text")) as idx:
            idx.put("d1", {"heading": "Alpha", "text": "first document about gardening"})
            idx.put("d2", {"heading": "Beta", "text": "second document about cooking"})
            assert [h.id for h in idx.search("gardening")] == ["d1"]
        with FullTextIndex(path, columns=("heading", "text")) as idx:
            assert len(idx) == 2
            hits = idx.search("heading:beta")
            assert [h.id for h in hits] == ["d2"]
            assert idx.get("d1")["heading"] == "Alpha"


def test_rebuild_and_closed():
    idx = FullTextIndex()
    seeded(idx)
    idx.rebuild()
    assert idx.search("append")
    idx.close()
    idx.close()  # idempotent
    for fn in (lambda: idx.search("x"), lambda: idx.put("a", {"title": "t"})):
        try:
            fn()
        except FtsError:
            pass
        else:
            raise AssertionError("expected FtsError after close")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-437 PASS: std.fts ({len(tests)} tests) - SQLite FTS5 BM25 search, snippets, "
          "phrases")
    print("WHISP437_FTS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
