"""WHISP-441 acceptance: std.docstore JSON DB with secondary indexes.

Run: python tests/v02/test_whisp_441_docstore.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.docstore_lib import DocStore, DocStoreError  # noqa: E402

USERS = {
    "u1": {"name": "Ada", "age": 30, "admin": True, "tags": ["db", "web"],
           "address": {"city": "Paris", "zip": "75001"}},
    "u2": {"name": "Bo", "age": 41, "admin": False, "tags": ["web"],
           "address": {"city": "Lyon", "zip": "69001"}},
    "u3": {"name": "Cy", "age": 25, "admin": True, "tags": ["db", "ml"],
           "address": {"city": "Paris", "zip": "75002"}},
}


def seeded(store: DocStore) -> DocStore:
    for uid, doc in USERS.items():
        store.put(uid, doc)
    return store


def names(docs):
    return sorted(d["name"] for d in docs)


def test_put_get_upsert_delete():
    with DocStore() as s:
        assert len(s) == 0 and s.get("u1") is None and "u1" not in s
        seeded(s)
        assert len(s) == 3 and s.ids() == ["u1", "u2", "u3"]
        assert s.get("u1")["address"]["city"] == "Paris"
        s.put("u1", {"name": "Ada2"})
        assert s.get("u1") == {"name": "Ada2"} and len(s) == 3
        assert s.delete("u1") is True and s.delete("u1") is False
        assert [d.get("name") for d in s.all()] == ["Bo", "Cy"]


def test_get_returns_copy_not_alias():
    with DocStore() as s:
        seeded(s)
        doc = s.get("u1")
        doc["name"] = "mutated"
        doc["address"]["city"] = "Nowhere"
        assert s.get("u1")["name"] == "Ada"
        assert s.get("u1")["address"]["city"] == "Paris"


def test_index_backfill_and_find_matches_scan():
    with DocStore() as s:
        seeded(s)
        # scan path (no index yet)
        assert names(s.find("address.city", "Paris")) == ["Ada", "Cy"]
        s.create_index("address.city")
        assert s.indexes() == ["address.city"]
        assert s.index_entry_count("address.city") == 3
        assert names(s.find("address.city", "Paris")) == ["Ada", "Cy"]
        assert names(s.find("address.city", "Lyon")) == ["Bo"]
        assert s.find("address.city", "Nowhere") == []
        # indexed and scanned agree on a second field too
        s.create_index("age")
        assert names(s.find("age", 30)) == ["Ada"]
        assert {d["name"] for d in s.query(lambda d: d["age"] == 30)} == {"Ada"}


def test_index_maintained_on_put_update_delete():
    with DocStore() as s:
        seeded(s)
        s.create_index("address.city")
        s.put("u4", {"name": "Di", "address": {"city": "Paris"}})
        assert names(s.find("address.city", "Paris")) == ["Ada", "Cy", "Di"]
        s.update("u2", {"address": {"city": "Paris", "zip": "69001"}})
        assert names(s.find("address.city", "Paris")) == ["Ada", "Bo", "Cy", "Di"]
        assert s.find("address.city", "Lyon") == []
        s.delete("u1")
        assert names(s.find("address.city", "Paris")) == ["Bo", "Cy", "Di"]
        assert s.index_entry_count("address.city") == 3


def test_list_field_indexing():
    with DocStore() as s:
        seeded(s)
        s.create_index("tags")
        assert names(s.find("tags", "db")) == ["Ada", "Cy"]
        assert names(s.find("tags", "web")) == ["Ada", "Bo"]
        assert s.find("tags", "nope") == []
        # tags u1:2 + u2:1 + u3:2 = 5 entries
        assert s.index_entry_count("tags") == 5


def test_bool_distinct_from_int():
    with DocStore() as s:
        seeded(s)
        s.create_index("admin")
        assert names(s.find("admin", True)) == ["Ada", "Cy"]
        assert s.find("admin", 1) == []          # True is not 1 in the index
        s.create_index("age")
        assert s.find("age", True) == []          # and 30 is not True


def test_find_range_indexed_and_scanned():
    with DocStore() as s:
        seeded(s)
        assert names(s.find_range("age", 26, 40)) == ["Ada"]
        s.create_index("age")
        assert names(s.find_range("age", 26, 40)) == ["Ada"]
        assert names(s.find_range("age", hi=30)) == ["Ada", "Cy"]
        assert names(s.find_range("age", lo=41)) == ["Bo"]
        assert s.find_range("age", 100, 200) == []


def test_find_all_and_query():
    with DocStore() as s:
        seeded(s)
        s.create_index("address.city")
        hits = s.find_all({"address.city": "Paris", "admin": True})
        assert names(hits) == ["Ada", "Cy"]
        assert names(s.find_all({"address.city": "Paris", "admin": False})) == []
        assert len(s.find_all({})) == 3
        assert names(s.query(lambda d: d["age"] > 35)) == ["Bo"]


def test_drop_index_falls_back_to_scan():
    with DocStore() as s:
        seeded(s)
        s.create_index("address.city")
        assert s.drop_index("address.city") is True
        assert s.drop_index("address.city") is False
        assert s.indexes() == [] and s.index_entry_count("address.city") == 0
        assert names(s.find("address.city", "Paris")) == ["Ada", "Cy"]


def test_persistence_across_reopen():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "store.db"
        with DocStore(path) as s:
            seeded(s)
            s.create_index("address.city")
        with DocStore(path) as s2:
            assert len(s2) == 3
            assert s2.indexes() == ["address.city"]
            assert names(s2.find("address.city", "Paris")) == ["Ada", "Cy"]
            s2.put("u4", {"name": "Di", "address": {"city": "Rome"}})
        with DocStore(path) as s3:
            assert "u4" in s3 and s3.get("u4")["address"]["city"] == "Rome"


def test_update_merges_and_missing_raises():
    with DocStore() as s:
        seeded(s)
        out = s.update("u1", {"age": 31})
        assert out["age"] == 31 and out["name"] == "Ada"  # shallow merge keeps rest
        try:
            s.update("ghost", {"age": 1})
        except DocStoreError:
            pass
        else:
            raise AssertionError("expected DocStoreError updating missing doc")


def test_validation_and_closed():
    with DocStore() as s:
        for fn in (
            lambda: s.put("", {"a": 1}),
            lambda: s.put("x", [1, 2]),
            lambda: s.put("x", {"bad": object()}),
            lambda: s.get(123),
            lambda: s.query("not-callable"),
        ):
            try:
                fn()
            except DocStoreError:
                pass
            else:
                raise AssertionError("expected DocStoreError")
    s2 = DocStore()
    s2.close()
    try:
        s2.put("x", {})
    except DocStoreError:
        pass
    else:
        raise AssertionError("expected DocStoreError after close")
    s2.close()  # idempotent


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-441 PASS: std.docstore ({len(tests)} tests) - JSON docs, secondary indexes, "
          "persistence")
    print("WHISP441_DOCSTORE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
