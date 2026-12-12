"""APEX-110 acceptance: export/reimport round-trips with integrity verification."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.memory.export_io import (  # noqa: E402
    ExportIntegrityError,
    MemoryItem,
    ProjectMemoryStore,
    export_memory,
    import_memory,
    load_bundle,
)


def _store_with_items():
    s = ProjectMemoryStore()
    s.add(MemoryItem("note-1", "note", "the cache is warm", ["perf"], {"src": "bench"}))
    s.add(MemoryItem("dec-1", "decision", "ship v2 on friday", [], {}))
    s.add(MemoryItem("fact-1", "fact", "orbit at dawn", ["astro"], {"confidence": 0.9}))
    return s


def test_round_trip_export_import_identical(tmp_path):
    src = _store_with_items()
    path = tmp_path / "bundle.json"
    bundle = export_memory(src, path, project="demo")
    assert bundle["item_count"] == 3 and bundle["project"] == "demo"
    dst = ProjectMemoryStore()
    report = import_memory(dst, path)
    assert sorted(report.imported) == ["dec-1", "fact-1", "note-1"]
    assert len(dst) == 3
    for item in src.list_items():
        got = dst.get(item.item_id)
        assert got.content == item.content and got.kind == item.kind
        assert got.tags == item.tags and got.metadata == item.metadata
        assert got.content_sha256 == item.content_sha256


def test_export_is_deterministic(tmp_path):
    src = _store_with_items()
    b1 = export_memory(src, tmp_path / "a.json", project="demo")
    b2 = export_memory(src, tmp_path / "b.json", project="demo")
    assert b1["manifest_sha256"] == b2["manifest_sha256"]
    # Item order in the source does not matter (canonical sort by id).
    reordered = ProjectMemoryStore()
    for it in reversed(src.list_items()):
        reordered.add(it)
    b3 = export_memory(reordered, tmp_path / "c.json", project="demo")
    assert b3["manifest_sha256"] == b1["manifest_sha256"]


def test_tampered_content_rejected(tmp_path):
    src = _store_with_items()
    path = tmp_path / "bundle.json"
    export_memory(src, path)
    data = json.loads(path.read_text())
    data["items"][0]["content"] = "tampered payload"
    path.write_text(json.dumps(data))
    with pytest.raises(ExportIntegrityError):
        load_bundle(path)
    dst = ProjectMemoryStore()
    with pytest.raises(ExportIntegrityError):
        import_memory(dst, path)
    assert len(dst) == 0  # nothing half-imported


def test_tampered_manifest_and_version_rejected(tmp_path):
    src = _store_with_items()
    path = tmp_path / "bundle.json"
    export_memory(src, path)
    original = path.read_text()
    data = json.loads(original)
    data["manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ExportIntegrityError, match="manifest"):
        load_bundle(path)
    data = json.loads(original)
    data["format_version"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(ExportIntegrityError, match="version"):
        load_bundle(path)


def test_conflict_policies(tmp_path):
    src = _store_with_items()
    path = tmp_path / "bundle.json"
    export_memory(src, path)
    dst = ProjectMemoryStore()
    dst.add(MemoryItem("note-1", "note", "stale local copy", [], {}))
    # skip (default): existing id untouched
    rep = import_memory(dst, path, on_conflict="skip")
    assert rep.skipped == ["note-1"] and dst.get("note-1").content == "stale local copy"
    # overwrite: bundle wins for every existing id; nothing new imported
    rep2 = import_memory(dst, path, on_conflict="overwrite")
    assert set(rep2.overwritten) == {"note-1", "dec-1", "fact-1"} and rep2.imported == []
    assert dst.get("note-1").content == "the cache is warm"
    # error: raises, store unchanged for the conflicting item
    with pytest.raises(ExportIntegrityError):
        import_memory(dst, path, on_conflict="error")
    with pytest.raises(ValueError):
        import_memory(dst, path, on_conflict="merge")


def test_empty_store_round_trip(tmp_path):
    path = tmp_path / "empty.json"
    bundle = export_memory(ProjectMemoryStore(), path, project="empty")
    assert bundle["item_count"] == 0
    dst = ProjectMemoryStore()
    report = import_memory(dst, path)
    assert report.imported == [] and len(dst) == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: memory export/reimport round-trips; tampering and conflicts handled explicitly")
        print("APEX-110 PASS: project memory export & reimport")
    raise SystemExit(rc)
