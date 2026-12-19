"""Tests for APEX2-011: Persona memory export/import JSON & Markdown transcripts."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.personas_v2.memory_io import (  # noqa: E402
    SCHEMA,
    MemoryIOError,
    build_export,
    collect_memories,
    export_all,
    export_json,
    export_markdown,
    import_json,
    parse_json,
    validate_export,
)
from apex.personas_v2.memory_store import PersonaMemoryStore  # noqa: E402


def _seeded_store(tmp_path, name="mem.db"):
    store = PersonaMemoryStore(tmp_path / name)
    store.add_memory("arch", "Use Postgres RLS", importance=0.9, tags=["db"], created_at=1000.0)
    store.add_memory("arch", "Service boundaries", importance=0.5, tags=[], created_at=2000.0)
    store.add_memory("sec", "Rotate keys", importance=0.8, tags=["keys", "ops"], created_at=1500.0)
    return store


def test_collect_from_store_filtering(tmp_path):
    store = _seeded_store(tmp_path)
    all_mem = collect_memories(store)
    assert sorted(all_mem) == ["arch", "sec"]
    assert [e["content"] for e in all_mem["arch"]] == ["Use Postgres RLS", "Service boundaries"]
    assert all_mem["sec"][0]["tags"] == ["keys", "ops"]
    only = collect_memories(store, persona_ids=["sec"])
    assert list(only) == ["sec"]
    assert collect_memories(store, persona_ids=["nobody"]) == {"nobody": []}


def test_json_roundtrip_into_new_store(tmp_path):
    store = _seeded_store(tmp_path)
    text = export_json(store, tmp_path / "export.json")
    path = tmp_path / "export.json"
    assert path.exists()
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema"] == SCHEMA
    assert isinstance(doc["exported_at"], float)
    assert doc["personas"]["arch"][0]["importance"] == 0.9

    store2 = PersonaMemoryStore(tmp_path / "import.db")
    report = import_json(store2, text)
    assert report.imported == 3
    assert report.skipped == 0
    assert report.replaced == 0
    assert report.personas == ["arch", "sec"]
    arch = store2.query_memories("arch", limit=10)
    assert [m["content"] for m in arch] == ["Use Postgres RLS", "Service boundaries"]
    assert [m["tags"] for m in arch] == [["db"], []]
    assert abs(arch[0]["created_at"] - 1000.0) < 1e-6
    assert abs(arch[0]["importance"] - 0.9) < 1e-6


def test_mapping_source_and_target_with_skip_duplicates(tmp_path):
    source = {
        "a": [{"content": "hello", "created_at": 10.0}, {"content": "bye"}],
        "b": [],
    }
    text = export_json(source)
    doc = json.loads(text)
    assert doc["personas"]["a"][0]["importance"] == 0.5
    assert doc["personas"]["a"][1]["tags"] == []

    target = {"a": [{"content": "hello", "created_at": 10.0, "importance": 0.5, "tags": []}]}
    r1 = import_json(target, text, skip_duplicates=True)
    assert r1.imported == 1 and r1.skipped == 1
    assert [e["content"] for e in target["a"]] == ["hello", "bye"]
    # Without skip_duplicates, merge re-imports everything
    r2 = import_json(target, text)
    assert r2.imported == 2 and r2.skipped == 0
    # Replace mode empties existing entries first
    r3 = import_json(target, text, mode="replace")
    assert r3.replaced == 4 and r3.imported == 2
    assert [e["content"] for e in target["a"]] == ["hello", "bye"]


def test_replace_mode_against_store(tmp_path):
    store = _seeded_store(tmp_path)
    doc = {"schema": SCHEMA, "personas": {"sec": [{"content": "new key policy"}]}}
    report = import_json(store, doc, mode="replace")
    assert report.replaced == 1 and report.imported == 1
    assert [m["content"] for m in store.query_memories("sec", limit=10)] == ["new key policy"]
    # arch untouched by replace of sec
    assert len(store.query_memories("arch", limit=10)) == 2


def test_markdown_export_content_and_file(tmp_path):
    store = _seeded_store(tmp_path)
    md_path = tmp_path / "out" / "transcript.md"
    md = export_markdown(store, md_path, title="Roundtable Memory")
    assert md_path.read_text(encoding="utf-8") == md
    assert md.startswith("# Roundtable Memory\n")
    assert "## arch" in md and "## sec" in md
    assert "1970-01-01 00:16:40 UTC" in md  # 1000s epoch
    assert "importance 0.90" in md
    assert "`#db`" in md and "`#keys` `#ops`" in md
    assert "_Exported 3 memories across 2 personas._" in md
    # Multiline content flattened into one bullet
    store.add_memory("ux", "line one\nline two", created_at=3000.0)
    md2 = export_markdown(store, persona_ids=["ux"])
    assert "- **" in md2 and "line one line two" in md2
    assert "_Exported 1 memories across 1 personas._" in md2


def test_export_all_writes_both_files(tmp_path):
    store = _seeded_store(tmp_path)
    paths = export_all(store, tmp_path / "bundle", stem="snapshot")
    assert Path(paths["json"]).name == "snapshot.json"
    assert Path(paths["markdown"]).name == "snapshot.md"
    assert Path(paths["json"]).exists() and Path(paths["markdown"]).exists()
    doc = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
    assert len(doc["personas"]["arch"]) == 2


def test_validation_errors():
    bad_docs = [
        None,
        {},
        {"schema": "wrong", "personas": {}},
        {"schema": SCHEMA},
        {"schema": SCHEMA, "personas": []},
        {"schema": SCHEMA, "personas": {"": []}},
        {"schema": SCHEMA, "personas": {"a": "nope"}},
        {"schema": SCHEMA, "personas": {"a": [{"content": "  "}]}},
        {"schema": SCHEMA, "personas": {"a": [{"content": "x", "importance": "high"}]}},
        {"schema": SCHEMA, "personas": {"a": [{"content": "x", "tags": [1]}]}},
        {"schema": SCHEMA, "personas": {"a": [{"content": "x", "created_at": "yesterday"}]}},
        {"schema": SCHEMA, "personas": {"a": ["plain string"]}},
    ]
    for doc in bad_docs:
        try:
            validate_export(doc)
            raise AssertionError(f"expected MemoryIOError for {doc!r}")
        except MemoryIOError:
            pass
    try:
        parse_json("{not json")
        raise AssertionError("expected MemoryIOError for bad JSON")
    except MemoryIOError:
        pass
    assert parse_json(json.dumps({"schema": SCHEMA, "personas": {}})) == {}
    # importance clamped into [0, 1]
    norm = validate_export({"schema": SCHEMA, "personas": {"a": [{"content": "x", "importance": 5}]}})
    assert norm["a"][0]["importance"] == 1.0


def test_import_rejects_bad_target_or_mode(tmp_path):
    doc = {"schema": SCHEMA, "personas": {"a": [{"content": "x"}]}}
    try:
        import_json({"a": []}, doc, mode="append")
        raise AssertionError("expected bad mode error")
    except MemoryIOError:
        pass
    try:
        import_json(object(), doc)
        raise AssertionError("expected bad target error")
    except MemoryIOError:
        pass
    try:
        collect_memories(object())
        raise AssertionError("expected unsupported source error")
    except MemoryIOError:
        pass
    try:
        collect_memories(tmp_path / "missing.db")
        raise AssertionError("expected missing db error")
    except MemoryIOError:
        pass


def test_build_export_deterministic_timestamp():
    doc = build_export({"a": [{"content": "hi"}]}, exported_at=42.5)
    assert doc["exported_at"] == 42.5
    assert doc["personas"]["a"][0]["content"] == "hi"


if __name__ == "__main__":
    import tempfile

    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            if "tmp_path" in fn.__code__.co_varnames:
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
                    fn(Path(d))
            else:
                fn()
            print("PASS", name)
    print("APEX2-011_PASS: memory_io test suite passed")
