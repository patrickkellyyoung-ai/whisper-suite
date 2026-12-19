"""WHISP-427 acceptance: std.vec local vector index (cosine/L2/metadata).

Run: python tests/v02/test_whisp_427_vec.py
"""
from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.fs import Err, Ok  # noqa: E402
from whisper_lang.stdlib.vec_lib import (  # noqa: E402
    VectorIndex, cosine_similarity, hash_embed,
)


def approx(a, b, eps=1e-9):
    return abs(a - b) <= eps


def seeded() -> VectorIndex:
    idx = VectorIndex()
    idx.add("east", [1.0, 0.0], {"kind": "note", "lang": "en"})
    idx.add("diag", [1.0, 1.0], {"kind": "note", "lang": "fr"})
    idx.add("north", [0.0, 1.0], {"kind": "code", "lang": "en"})
    idx.add("west", [-1.0, 0.0], {"kind": "code", "lang": "fr"})
    return idx


def test_cosine_ranking_and_scores():
    idx = seeded()
    hits = idx.search([1.0, 0.0], k=4, metric="cosine")
    assert [h.id for h in hits] == ["east", "diag", "north", "west"], hits
    assert approx(hits[0].score, 1.0) and approx(hits[0].distance, 0.0)
    assert approx(hits[1].score, 1 / math.sqrt(2))
    assert approx(hits[2].score, 0.0) and approx(hits[3].score, -1.0)
    assert hits[0].metadata == {"kind": "note", "lang": "en"}


def test_l2_and_dot_metrics():
    idx = seeded()
    hits = idx.search([1.0, 0.0], k=2, metric="l2")
    assert [h.id for h in hits] == ["east", "diag"]
    assert approx(hits[0].distance, 0.0) and approx(hits[1].distance, 1.0)
    assert hits[0].score >= hits[1].score  # score always higher-is-better
    hits = idx.search([2.0, 0.0], k=2, metric="dot")
    # east [1,0] and diag [1,1] both dot to 2.0 against [2,0]; tie -> id order
    assert [h.id for h in hits] == ["diag", "east"], hits
    assert all(approx(h.score, 2.0) for h in hits)
    both = idx.search([1.0, 1.0], k=1, metric="dot")
    assert both[0].id == "diag" and approx(both[0].score, 2.0)


def test_k_limit_and_empty_index():
    idx = seeded()
    assert len(idx.search([1.0, 0.0], k=2)) == 2
    assert idx.search([1.0, 0.0], k=0) == []
    empty = VectorIndex(dim=3)
    assert empty.search([1.0, 0.0, 0.0]) == []
    assert len(empty) == 0 and empty.stats() == {"count": 0, "dim": 3}


def test_metadata_filter_dict_and_callable():
    idx = seeded()
    hits = idx.search([1.0, 0.0], filter={"kind": "note"})
    assert [h.id for h in hits] == ["east", "diag"]
    hits = idx.search([1.0, 0.0], filter={"kind": "note", "lang": "fr"})
    assert [h.id for h in hits] == ["diag"]
    hits = idx.search([1.0, 0.0], filter=lambda m: m.get("lang") == "en")
    assert {h.id for h in hits} == {"east", "north"}


def test_range_search():
    idx = seeded()
    hits = idx.range_search([1.0, 0.0], 0.7, metric="cosine")
    assert [h.id for h in hits] == ["east", "diag"]
    hits = idx.range_search([1.0, 0.0], 1.0, metric="l2")
    assert [h.id for h in hits] == ["east", "diag"]
    assert idx.range_search([1.0, 0.0], 1.5, metric="cosine") == []


def test_upsert_remove_get():
    idx = seeded()
    idx.add("east", [0.0, -1.0], {"kind": "moved"})
    vec, meta = idx.get("east")
    assert vec == (0.0, -1.0) and meta == {"kind": "moved"} and len(idx) == 4
    assert idx.get("nope") is None
    assert idx.remove("east") is True and idx.remove("east") is False
    assert "east" not in idx and len(idx) == 3
    assert idx.ids() == ["diag", "north", "west"]


def test_validation_errors():
    idx = VectorIndex(dim=2)
    for bad_call in (
        lambda: idx.add("x", [1.0]),
        lambda: idx.add("x", []),
        lambda: idx.add("x", [float("nan"), 1.0]),
        lambda: idx.add("x", [float("inf"), 1.0]),
        lambda: idx.add("", [1.0, 2.0]),
        lambda: idx.add("x", ["a", "b"]),
        lambda: idx.search([1.0]),
        lambda: idx.search([1.0, 2.0], metric="manhattan"),
        lambda: idx.search([1.0, 2.0], k=-1),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_zero_vector_cosine_is_zero():
    idx = VectorIndex()
    idx.add("zero", [0.0, 0.0])
    idx.add("one", [1.0, 0.0])
    hits = {h.id: h for h in idx.search([1.0, 0.0])}
    assert approx(hits["zero"].score, 0.0)
    zero_q = {h.id: h for h in idx.search([0.0, 0.0])}
    assert all(approx(h.score, 0.0) for h in zero_q.values())
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_save_load_roundtrip():
    idx = seeded()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "idx" / "vec.json"
        r = idx.save(path)
        assert isinstance(r, Ok) and path.is_file()
        loaded = VectorIndex.load(path)
        assert isinstance(loaded, Ok), loaded
        li = loaded.value
        assert li.stats() == {"count": 4, "dim": 2}
        assert [h.id for h in li.search([1.0, 0.0], k=4)] == \
               [h.id for h in idx.search([1.0, 0.0], k=4)]
        assert li.get("diag")[1] == {"kind": "note", "lang": "fr"}
        assert isinstance(VectorIndex.load(Path(td) / "missing.json"), Err)
        bad = Path(td) / "bad.json"
        bad.write_text('{"format": "nope"}', encoding="utf-8")
        r2 = VectorIndex.load(bad)
        assert isinstance(r2, Err) and r2.error.code == "EFORMAT"


def test_hash_embed_text_search():
    a = hash_embed("the cat sat on the mat", dim=64)
    b = hash_embed("the cat sat on the mat", dim=64)
    assert a == b and approx(cosine_similarity(a, b), 1.0)
    idx = VectorIndex(dim=64)
    idx.add("cats", hash_embed("cats and kittens are small animals"))
    idx.add("stock", hash_embed("bond yields rose in the market today"))
    idx.add("dogs", hash_embed("dogs and puppies are loyal animals"))
    hits = idx.search(hash_embed("cats kittens small animals"), k=3)
    assert hits[0].id == "cats", [(h.id, h.score) for h in hits]
    assert hits[0].score > hits[-1].score


def test_add_many_and_tiebreak_determinism():
    idx = VectorIndex()
    assert idx.add_many([("b", [1.0, 0.0]), ("a", [1.0, 0.0], {"x": 1})]) == 2
    hits = idx.search([1.0, 0.0])
    assert [h.id for h in hits] == ["a", "b"]  # equal scores -> id order


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-427 PASS: std.vec ({len(tests)} tests) - cosine/L2/dot index "
          "with metadata filters, range search, persistence")
    print("WHISP427_VEC_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
