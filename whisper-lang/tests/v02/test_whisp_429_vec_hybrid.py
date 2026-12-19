"""WHISP-429 acceptance: std.vec hybrid BM25 + cosine search.

Run: python tests/v02/test_whisp_429_vec_hybrid.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.vec_hybrid import HybridIndex  # noqa: E402
from whisper_lang.stdlib.vec_lib import hash_embed  # noqa: E402

CORPUS = [
    ("cats", "cats and kittens are small furry animals", [1.0, 0.0, 0.0], {"kind": "animal"}),
    ("dogs", "dogs and puppies are loyal animals", [0.9, 0.1, 0.0], {"kind": "animal"}),
    ("bonds", "bond yields rose in the market today", [0.0, 0.0, 1.0], {"kind": "finance"}),
    ("stocks", "stocks and shares fell in the market", [0.0, 0.1, 0.9], {"kind": "finance"}),
]


def seeded() -> HybridIndex:
    idx = HybridIndex(dim=3)
    for item_id, text, vec, meta in CORPUS:
        idx.add(item_id, text, vector=vec, metadata=meta)
    return idx


def test_pure_lexical_alpha_zero():
    idx = seeded()
    hits = idx.search("kittens animals", alpha=0.0, k=4)
    assert hits[0].id == "cats", [(h.id, h.bm25) for h in hits]
    assert hits[0].bm25 > 0 and hits[-1].bm25 == 0.0
    assert idx.search("kittens animals", alpha=0.0, k=1)[0].bm25 > 0


def test_pure_semantic_alpha_one():
    idx = seeded()
    # query vector points at finance even though text says animals
    hits = idx.search("animals", query_vector=[0.0, 0.0, 1.0], alpha=1.0, k=4)
    assert hits[0].id == "bonds", [(h.id, h.cosine) for h in hits]
    assert abs(hits[0].cosine - 1.0) < 1e-9


def test_hybrid_balanced_and_normalization():
    idx = seeded()
    hits = idx.search("small animals", alpha=0.5, k=4)
    assert hits[0].id == "cats", [(h.id, h.score, h.cosine, h.bm25) for h in hits]
    assert all(0.0 <= h.score <= 1.0 for h in hits)
    assert hits[0].score > hits[-1].score
    # fused score is between the two normalized components by construction:
    # top hit under balanced weights leads on at least one raw signal
    assert hits[0].bm25 == max(h.bm25 for h in hits) or \
        hits[0].cosine == max(h.cosine for h in hits)


def test_alpha_extremes_change_ranking():
    idx = seeded()
    lexical = idx.search("market", alpha=0.0, k=2)
    semantic = idx.search("market", query_vector=[1.0, 0.0, 0.0], alpha=1.0, k=2)
    assert lexical[0].id in ("bonds", "stocks")
    assert semantic[0].id == "cats"  # vector wins regardless of the word


def test_rrf_mode():
    idx = seeded()
    hits = idx.search("market animals", mode="rrf", k=4)
    assert len(hits) == 4
    assert all(h.score > 0 for h in hits)
    # RRF scores are sums of 1/(60+rank) terms, so all < 2/60
    assert all(h.score < 2 / 60 for h in hits)
    top = idx.search("kittens", query_vector=[1.0, 0.0, 0.0], mode="rrf", k=1)
    assert top[0].id == "cats"  # #1 on both rankings wins RRF outright


def test_metadata_filter():
    idx = seeded()
    hits = idx.search("market", filter={"kind": "finance"}, k=4)
    assert {h.id for h in hits} == {"bonds", "stocks"}
    hits = idx.search("animals", filter=lambda m: m["kind"] == "animal", k=4)
    assert {h.id for h in hits} == {"cats", "dogs"}


def test_explain_sums_to_bm25():
    idx = seeded()
    parts = idx.explain("cats", "kittens animals")
    assert set(parts) == {"kittens", "animals", "total"}
    assert abs(sum(v for k, v in parts.items() if k != "total") - parts["total"]) < 1e-12
    hit = idx.search("kittens animals", alpha=0.0, k=1)[0]
    assert hit.id == "cats" and abs(hit.bm25 - parts["total"]) < 1e-12
    assert idx.explain("bonds", "kittens")["kittens"] == 0.0
    try:
        idx.explain("nope", "x")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown id")


def test_text_only_hash_vectors():
    idx = HybridIndex(dim=64)
    idx.add("a", "the quick brown fox jumps over the lazy dog")
    idx.add("b", "quantum chromodynamics and gauge theories in physics")
    hits = idx.search("quick brown fox", alpha=0.5, k=2)
    assert hits[0].id == "a", [(h.id, h.score, h.cosine, h.bm25) for h in hits]
    assert hits[0].cosine > 0.3  # hash vectors of shared vocab are close


def test_remove_and_validation():
    idx = seeded()
    assert idx.remove("bonds") is True and idx.remove("bonds") is False
    assert "bonds" not in idx and len(idx) == 3
    for bad in (
        lambda: idx.search("x", alpha=1.5),
        lambda: idx.search("x", alpha=-0.1),
        lambda: idx.search("x", mode="magic"),
        lambda: idx.search("x", k=-1),
        lambda: idx.add("bad", "text", vector=[1.0, 2.0]),  # dim mismatch (idx dim=3)
    ):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_empty_and_no_match():
    idx = HybridIndex(dim=4)
    assert idx.search("anything") == []
    idx.add("only", "some document about gardening", vector=[1.0, 0.0, 0.0, 0.0])
    hits = idx.search("zzzznomatch", alpha=0.0, k=5)
    assert len(hits) == 1 and hits[0].bm25 == 0.0 and hits[0].score == 0.0
    hits = idx.search("gardening", k=0)
    assert hits == []


def test_explicit_vectors_preferred_over_hash():
    idx = HybridIndex(dim=2)
    idx.add("x", "unrelated words here", vector=[0.0, 1.0])
    idx.add("y", "unrelated words here", vector=[1.0, 0.0])
    hits = idx.search("anything", query_vector=[1.0, 0.0], alpha=1.0, k=2)
    assert hits[0].id == "y" and abs(hits[0].cosine - 1.0) < 1e-9
    # hash_embed is still the default when no vector is supplied
    idx2 = HybridIndex(dim=32)
    idx2.add("h", "hello vector world")
    raw = idx2._vectors.get("h")[0]
    assert list(raw) == hash_embed("hello vector world", dim=32)


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-429 PASS: hybrid BM25+cosine ({len(tests)} tests) - weighted & RRF fusion")
    print("WHISP429_VEC_HYBRID_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
