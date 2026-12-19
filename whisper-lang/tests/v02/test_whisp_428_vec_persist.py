"""WHISP-428 acceptance: std.vec persistent disk + incremental upsert/delete.

Run: python tests/v02/test_whisp_428_vec_persist.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.vec_persist import (  # noqa: E402
    JOURNAL_NAME, SNAPSHOT_NAME, PersistentVectorIndex, PersistError,
)


def reopen(path):
    idx = PersistentVectorIndex(path)
    return idx


def test_incremental_upsert_delete_survive_reopen():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        idx.add("a", [1.0, 0.0], {"kind": "note"})
        idx.add("b", [0.0, 1.0], {"kind": "code"})
        idx.add("c", [1.0, 1.0])
        idx.close()

        idx = reopen(d)
        assert idx.ids() == ["a", "b", "c"]
        assert [h.id for h in idx.search([1.0, 0.0], k=1)] == ["a"]
        assert idx.get("a")[1] == {"kind": "note"}
        # incremental mutations after reopen
        idx.add("a", [0.0, -1.0], {"kind": "moved"})   # upsert replaces
        assert idx.remove("b") is True
        assert idx.remove("b") is False                # no-op delete: no journal record
        idx.close()

        idx = reopen(d)
        assert idx.ids() == ["a", "c"]
        assert idx.get("a") == ((0.0, -1.0), {"kind": "moved"})
        idx.close()


def test_journal_records_are_sequenced_and_typed():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        idx.add("x", [1.0, 2.0])
        idx.add_many([("y", [3.0, 4.0], {"m": 1}), ("z", [5.0, 6.0])])
        idx.remove("x")
        idx.close()
        lines = (d / JOURNAL_NAME).read_text(encoding="utf-8").splitlines()
        records = [json.loads(l) for l in lines]
        assert [r["op"] for r in records] == ["upsert", "batch", "delete"]
        assert [r["seq"] for r in records] == [1, 2, 3]
        assert records[1]["items"][0][0] == "y"
        assert not (d / SNAPSHOT_NAME).exists()  # journal-only until compact


def test_compact_snapshots_and_truncates_journal():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        for i in range(5):
            idx.add(f"i{i}", [float(i), 1.0])
        idx.compact()
        assert (d / SNAPSHOT_NAME).is_file()
        assert (d / JOURNAL_NAME).read_text(encoding="utf-8") == ""
        idx.add("late", [9.0, 0.0])   # journal continues after compaction
        idx.close()
        idx = reopen(d)
        assert idx.ids() == ["i0", "i1", "i2", "i3", "i4", "late"]
        assert [h.id for h in idx.search([9.0, 0.0], k=1)] == ["late"]
        idx.close()
        # no temp snapshot litter
        assert not (d / (SNAPSHOT_NAME + ".tmp")).exists()


def test_auto_compaction_at_limit():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d, journal_limit=3)
        for i in range(3):
            idx.add(f"i{i}", [float(i)])
        assert not (d / SNAPSHOT_NAME).exists()
        idx.add("i3", [3.0])          # 4th line > limit 3 -> auto-compact
        assert (d / SNAPSHOT_NAME).is_file()
        assert (d / JOURNAL_NAME).read_text(encoding="utf-8") == ""
        idx.close()
        idx = reopen(d)
        assert idx.ids() == ["i0", "i1", "i2", "i3"]
        idx.close()


def test_torn_journal_tail_is_skipped_and_truncated():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        idx.add("a", [1.0, 0.0])
        idx.close()
        # simulate a crash mid-write: partial JSON line, no newline
        with open(d / JOURNAL_NAME, "a", encoding="utf-8") as fh:
            fh.write('{"seq": 2, "op": "upsert", "id": "b", "vec')
        idx = reopen(d)
        assert idx.ids() == ["a"] and idx.skipped_journal_lines == 1
        # journal was truncated to well-formed lines; new writes append cleanly
        idx.add("b", [0.0, 1.0])
        idx.close()
        for line in (d / JOURNAL_NAME).read_text(encoding="utf-8").splitlines():
            json.loads(line)  # every remaining line parses
        idx = reopen(d)
        assert idx.ids() == ["a", "b"]
        idx.close()


def test_corrupt_snapshot_raises():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        idx.add("a", [1.0])
        idx.compact()
        idx.close()
        (d / SNAPSHOT_NAME).write_text("{ not json", encoding="utf-8")
        try:
            PersistentVectorIndex(d)
        except PersistError:
            pass
        else:
            raise AssertionError("expected PersistError for corrupt snapshot")


def test_clear_is_journaled():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d)
        idx.add_many([("a", [1.0]), ("b", [2.0])])
        idx.clear()
        assert len(idx) == 0
        idx.close()
        idx = reopen(d)
        assert len(idx) == 0 and idx.ids() == []
        idx.add("new", [3.0])
        idx.close()
        idx = reopen(d)
        assert idx.ids() == ["new"]
        idx.close()


def test_context_manager_and_closed_guards():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        with PersistentVectorIndex(d) as idx:
            idx.add("a", [1.0, 0.0])
        try:
            idx.add("b", [0.0, 1.0])
        except PersistError:
            pass
        else:
            raise AssertionError("expected PersistError after close")
        idx2 = reopen(d)
        assert idx2.ids() == ["a"]
        idx2.close()


def test_search_parity_with_plain_index_after_reopen():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "idx"
        idx = PersistentVectorIndex(d, dim=2)
        idx.add("east", [1.0, 0.0], {"kind": "n"})
        idx.add("north", [0.0, 1.0], {"kind": "c"})
        idx.add("diag", [1.0, 1.0], {"kind": "n"})
        before = [(h.id, round(h.score, 9)) for h in idx.search([1.0, 0.2], k=3)]
        idx.close()
        idx = reopen(d)
        after = [(h.id, round(h.score, 9)) for h in idx.search([1.0, 0.2], k=3)]
        assert before == after
        filt = [h.id for h in idx.search([1.0, 0.2], filter={"kind": "c"})]
        assert filt == ["north"]
        idx.close()


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-428 PASS: std.vec persistence ({len(tests)} tests) - WAL journal, "
          "snapshots, torn-tail recovery")
    print("WHISP428_VEC_PERSIST_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
