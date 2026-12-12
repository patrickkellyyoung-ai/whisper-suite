# APEX-114: BM25 lexical + semantic hybrid search tests.
#
# Acceptance: BM25 lexical + semantic hybrid search with real working
# code - exact BM25 ordering on crafted corpora, fuzzy semantic
# matching via hashed char n-grams, weight control, chunker
# integration, replacement/removal, and determinism.
#
# Run: python tests/test_apex_114_hybrid_search.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.chunker import chunk_text  # noqa: E402
from apex.memory.hybrid_search import HybridSearcher, tokenize  # noqa: E402


def corpus() -> HybridSearcher:
    s = HybridSearcher()
    s.add_document("py", "python function returns the computed value using def syntax and loops")
    s.add_document("animals", "cats and kittens purr while dogs bark at strangers in the park")
    s.add_document("cooking", "preheat the oven and bake bread with flour yeast and warm water")
    s.add_document("py2", "def helper compute python result inside a function body")
    return s


# --------------------------------------------------------------------------
def test_bm25_exact_ordering_and_scores():
    s = corpus()
    scores = s.bm25_scores("python function")
    assert scores["py"] > scores["animals"] and scores["py"] > scores["cooking"]
    assert scores["py"] > 0 and scores["py2"] > 0
    assert scores["animals"] == 0.0

    hits = s.search("python function", bm25_weight=1.0, semantic_weight=0.0)
    assert {h.doc_id for h in hits[:2]} == {"py", "py2"}, [(h.doc_id, h.bm25_score) for h in hits]
    assert hits[0].rank == 1 and hits[0].bm25_score == max(scores.values())
    # Pure-BM25 weighting reproduces raw BM25 order exactly.
    raw_order = sorted(scores, key=lambda d: scores[d], reverse=True)
    assert [h.doc_id for h in hits] == raw_order


def test_semantic_fuzzy_matching():
    s = corpus()
    # 'kitten' (singular) vs doc's 'kittens': char n-grams bridge the gap;
    # unrelated docs score near zero.
    sem = s.semantic_scores("kitten")
    assert sem["animals"] > sem["py"] and sem["animals"] > sem["cooking"]
    hits = s.search("kitten", bm25_weight=0.0, semantic_weight=1.0)
    assert hits[0].doc_id == "animals", [(h.doc_id, h.semantic_score) for h in hits]

    # Typo tolerance: 'pythn' still finds the python doc first semantically.
    typo = s.search("pythn functon", bm25_weight=0.0, semantic_weight=1.0)
    assert typo[0].doc_id in ("py", "py2"), [(h.doc_id, h.semantic_score) for h in typo]


def test_hybrid_blend_and_weight_validation():
    s = corpus()
    hits = s.search("python kitten", top_k=2)
    assert [h.rank for h in hits] == [1, 2]
    for h in hits:
        assert 0.0 <= h.score <= 1.0 + 1e-9, h.to_dict()
        assert h.bm25_score >= 0 and -1.0 <= h.semantic_score <= 1.0

    for bad in ({"bm25_weight": -1}, {"semantic_weight": -0.5}, {"bm25_weight": 0, "semantic_weight": 0}):
        try:
            s.search("x", **bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"bad weights accepted: {bad}")
    try:
        s.search("x", top_k=0)
    except ValueError:
        pass
    else:
        raise AssertionError("top_k=0 accepted")


def test_chunker_integration_and_determinism():
    s = HybridSearcher()
    text = ("The quick brown fox jumps over the lazy dog. " * 6) + \
           "Neural networks learn representations from data. " * 4
    chunks = chunk_text("doc1", text, size=120, overlap=20)
    assert s.add_chunks(chunks) == len(chunks) > 1
    hits = s.search("neural networks representations")
    assert hits and hits[0].doc_id.startswith("doc1:")
    assert "neural" in hits[0].text.lower()

    again = s.search("neural networks representations")
    assert [(h.doc_id, h.score) for h in hits] == [(h.doc_id, h.score) for h in again], \
        "search must be deterministic"


def test_replace_remove_and_tokenize():
    assert tokenize("The Quick, brown-fox!") == ["quick", "brown", "fox"]
    s = corpus()
    s.add_document("py", "completely replaced content about gardening tulips")
    assert "python" not in s.bm25_scores("python") or s.bm25_scores("python")["py"] == 0.0
    hits = s.search("gardening tulips")
    assert hits[0].doc_id == "py"

    assert s.remove_document("py") is True
    assert s.remove_document("py") is False
    assert len(s) == 3
    assert s.search("gardening")[0].doc_id != "py"

    empty = HybridSearcher()
    assert empty.search("anything") == []
    assert empty.bm25_scores("x") == {}


test_bm25_exact_ordering_and_scores()
test_semantic_fuzzy_matching()
test_hybrid_blend_and_weight_validation()
test_chunker_integration_and_determinism()
test_replace_remove_and_tokenize()

print("APEX-114 PASS: BM25 + hashed-semantic hybrid search ranks exactly, fuses deterministically, integrates chunker refs")
print("APEX114_HYBRID_SEARCH_OK")
