"""Persona memory export/import as JSON and Markdown transcripts for Whisper APEX v2.0 Studio.

Supports any store exposing ``add_memory`` / ``delete_persona_memories`` /
``query_memories`` (such as :class:`apex.personas_v2.memory_store.PersonaMemoryStore`)
or a plain ``{persona_id: [entries]}`` mapping for offline tests and tooling.

JSON schema (``schema`` field): ``apex.persona_memory.v1``
    {
      "schema": "apex.persona_memory.v1",
      "exported_at": 1712345678.9,
      "personas": {
        "arch": [
          {"content": "...", "created_at": 1712345600.0, "importance": 0.7, "tags": ["db"]}
        ]
      }
    }
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

SCHEMA = "apex.persona_memory.v1"


class MemoryIOError(Exception):
    """Raised for malformed export/import data or invalid arguments."""


@dataclass
class ImportReport:
    """Summary of an import operation."""

    imported: int = 0
    skipped: int = 0
    replaced: int = 0
    personas: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "imported": self.imported,
            "skipped": self.skipped,
            "replaced": self.replaced,
            "personas": list(self.personas),
        }


def _normalise_entry(raw: Mapping[str, Any], persona_id: str) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise MemoryIOError(f"memory entry for {persona_id!r} must be an object")
    content = raw.get("content")
    if not isinstance(content, str) or not content.strip():
        raise MemoryIOError(f"memory entry for {persona_id!r} requires non-empty content")
    importance = raw.get("importance", 0.5)
    if not isinstance(importance, (int, float)) or isinstance(importance, bool):
        raise MemoryIOError("importance must be a number")
    importance = max(0.0, min(1.0, float(importance)))
    created_at = raw.get("created_at")
    if created_at is not None and (not isinstance(created_at, (int, float)) or isinstance(created_at, bool)):
        raise MemoryIOError("created_at must be a number or null")
    tags = raw.get("tags", [])
    if not isinstance(tags, (list, tuple)) or any(not isinstance(t, str) for t in tags):
        raise MemoryIOError("tags must be a list of strings")
    entry: Dict[str, Any] = {
        "content": content,
        "importance": importance,
        "tags": list(tags),
    }
    if created_at is not None:
        entry["created_at"] = float(created_at)
    return entry


def _collect_from_sqlite(db_path: str, persona_ids: Optional[Sequence[str]]) -> Dict[str, List[Dict[str, Any]]]:
    if not os.path.exists(db_path):
        raise MemoryIOError(f"memory store not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        table = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='persona_memories'"
        ).fetchone()
        if not table:
            raise MemoryIOError("database has no persona_memories table")
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(persona_memories)").fetchall()}
        if persona_ids is None:
            rows = conn.execute(
                "SELECT persona_id FROM persona_memories GROUP BY persona_id ORDER BY persona_id"
            ).fetchall()
            ids = [r["persona_id"] for r in rows]
        else:
            ids = list(dict.fromkeys(persona_ids))
        result: Dict[str, List[Dict[str, Any]]] = {}
        for pid in ids:
            select_cols = ["content", "created_at"]
            select_cols.append("importance" if "importance" in cols else "0.5 AS importance")
            select_cols.append("tags_json" if "tags_json" in cols else "'[]' AS tags_json")
            rows = conn.execute(
                f"SELECT {', '.join(select_cols)} FROM persona_memories WHERE persona_id=? "
                "ORDER BY created_at ASC, id ASC",
                (pid,),
            ).fetchall()
            entries = []
            for r in rows:
                try:
                    tags = json.loads(r["tags_json"]) if r["tags_json"] else []
                except (TypeError, ValueError):
                    tags = []
                entries.append(
                    {
                        "content": r["content"],
                        "created_at": r["created_at"],
                        "importance": r["importance"],
                        "tags": tags if isinstance(tags, list) else [],
                    }
                )
            if entries or persona_ids is not None:
                result[pid] = entries
        return result
    finally:
        conn.close()


def collect_memories(
    source: Any, persona_ids: Optional[Sequence[str]] = None
) -> Dict[str, List[Dict[str, Any]]]:
    """Collect memories from a memory store, SQLite path, or mapping."""
    if isinstance(source, Mapping):
        out: Dict[str, List[Dict[str, Any]]] = {}
        keys = list(persona_ids) if persona_ids is not None else sorted(source.keys())
        for pid in keys:
            entries = source.get(pid, [])
            if not isinstance(entries, (list, tuple)):
                raise MemoryIOError(f"memories for {pid!r} must be a list")
            out[str(pid)] = [_normalise_entry(e, str(pid)) for e in entries]
        return out
    if isinstance(source, (str, os.PathLike)):
        return _collect_from_sqlite(str(source), persona_ids)
    db_path = getattr(source, "db_path", None)
    if db_path:
        return _collect_from_sqlite(str(db_path), persona_ids)
    raise MemoryIOError("unsupported memory source; pass a store, db path, or mapping")


def build_export(source: Any, persona_ids: Optional[Sequence[str]] = None, exported_at: Optional[float] = None) -> Dict[str, Any]:
    """Build the JSON-serialisable export document."""
    personas = collect_memories(source, persona_ids)
    return {
        "schema": SCHEMA,
        "exported_at": float(exported_at) if exported_at is not None else __import__("time").time(),
        "personas": personas,
    }


def export_json(
    source: Any,
    path: Optional[str | os.PathLike] = None,
    persona_ids: Optional[Sequence[str]] = None,
    indent: int = 2,
) -> str:
    """Serialize memories to the export schema, optionally writing atomically to ``path``."""
    doc = build_export(source, persona_ids)
    text = json.dumps(doc, indent=indent, ensure_ascii=False, sort_keys=True)
    if path is not None:
        _atomic_write(Path(path), text + "\n")
    return text


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".memio-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def validate_export(doc: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Validate an export document and return normalised personas mapping."""
    if not isinstance(doc, Mapping):
        raise MemoryIOError("export document must be a JSON object")
    if doc.get("schema") != SCHEMA:
        raise MemoryIOError(f"unsupported schema: {doc.get('schema')!r}")
    personas = doc.get("personas")
    if not isinstance(personas, Mapping):
        raise MemoryIOError("export document requires a 'personas' object")
    normalised: Dict[str, List[Dict[str, Any]]] = {}
    for pid, entries in personas.items():
        if not isinstance(pid, str) or not pid.strip():
            raise MemoryIOError("persona_id must be a non-empty string")
        if not isinstance(entries, list):
            raise MemoryIOError(f"memories for {pid!r} must be a list")
        normalised[pid] = [_normalise_entry(e, pid) for e in entries]
    return normalised


def parse_json(source: str | bytes | Mapping[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """Parse and validate an export from JSON text, bytes, or an already-decoded mapping."""
    if isinstance(source, Mapping):
        return validate_export(source)
    if isinstance(source, bytes):
        source = source.decode("utf-8")
    if not isinstance(source, str):
        raise MemoryIOError("JSON source must be a string, bytes, or mapping")
    try:
        doc = json.loads(source)
    except json.JSONDecodeError as exc:
        raise MemoryIOError(f"invalid JSON: {exc}") from exc
    return validate_export(doc)


def import_json(
    target: Any,
    source: str | bytes | Mapping[str, Any],
    *,
    mode: str = "merge",
    skip_duplicates: bool = False,
) -> ImportReport:
    """Import memories into a store or dict; mode is 'merge' or 'replace'."""
    if mode not in ("merge", "replace"):
        raise MemoryIOError("mode must be 'merge' or 'replace'")
    personas = parse_json(source)
    report = ImportReport(personas=sorted(personas.keys()))
    is_mapping = isinstance(target, dict)
    if not is_mapping and not all(hasattr(target, name) for name in ("add_memory", "delete_persona_memories")):
        raise MemoryIOError("target must be a dict or memory store with add_memory/delete_persona_memories")

    for pid, entries in personas.items():
        existing: List[Dict[str, Any]] = []
        if skip_duplicates:
            if is_mapping:
                existing = list(target.get(pid, []))
            else:
                existing = list(target.query_memories(pid, limit=100000))
        existing_keys = {(e.get("content"), e.get("created_at")) for e in existing}
        if mode == "replace":
            if is_mapping:
                report.replaced += len(target.get(pid, []))
                target[pid] = []
            else:
                report.replaced += target.delete_persona_memories(pid)
            existing_keys = set()
        for entry in entries:
            if skip_duplicates and (entry["content"], entry.get("created_at")) in existing_keys:
                report.skipped += 1
                continue
            if is_mapping:
                target.setdefault(pid, []).append(dict(entry))
            else:
                target.add_memory(
                    pid,
                    entry["content"],
                    importance=entry["importance"],
                    tags=entry["tags"],
                    created_at=entry.get("created_at"),
                )
            existing_keys.add((entry["content"], entry.get("created_at")))
            report.imported += 1
    return report


def export_markdown(
    source: Any,
    path: Optional[str | os.PathLike] = None,
    persona_ids: Optional[Sequence[str]] = None,
    title: str = "Persona Memory Transcript",
) -> str:
    """Render memories as a human-readable Markdown transcript, optionally writing to disk."""
    personas = collect_memories(source, persona_ids)
    lines: List[str] = [f"# {title}", ""]
    total = 0
    for pid in sorted(personas.keys()):
        entries = personas[pid]
        lines.append(f"## {pid}")
        lines.append("")
        if not entries:
            lines.append("_No memories._")
            lines.append("")
            continue
        for entry in entries:
            total += 1
            ts = entry.get("created_at")
            when = (
                datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                if ts is not None
                else "unknown time"
            )
            tags = entry.get("tags") or []
            tag_text = (" " + " ".join(f"`#{t}`" for t in tags)) if tags else ""
            content = " ".join(str(entry["content"]).split())
            lines.append(f"- **{when}** (importance {entry['importance']:.2f}){tag_text}: {content}")
        lines.append("")
    lines.append(f"_Exported {total} memories across {len(personas)} personas._")
    lines.append("")
    text = "\n".join(lines)
    if path is not None:
        _atomic_write(Path(path), text)
    return text


def export_all(
    source: Any,
    out_dir: str | os.PathLike,
    stem: str = "persona_memories",
    persona_ids: Optional[Sequence[str]] = None,
) -> Dict[str, str]:
    """Write both JSON and Markdown exports into ``out_dir`` and return their paths."""
    directory = Path(out_dir)
    json_path = directory / f"{stem}.json"
    md_path = directory / f"{stem}.md"
    export_json(source, json_path, persona_ids)
    export_markdown(source, md_path, persona_ids)
    return {"json": str(json_path), "markdown": str(md_path)}


def main() -> int:
    import tempfile
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from apex.personas_v2.memory_store import PersonaMemoryStore

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        store = PersonaMemoryStore(tmp_path / "mem.db")
        store.add_memory("arch", "Use Postgres with RLS", importance=0.9, tags=["db", "security"], created_at=1000.0)
        store.add_memory("arch", "Split services by domain", importance=0.6, created_at=2000.0)
        store.add_memory("sec", "Rotate API keys quarterly", importance=0.8, tags=["keys"], created_at=1500.0)

        paths = export_all(store, tmp_path / "out")
        assert Path(paths["json"]).exists() and Path(paths["markdown"]).exists()
        md = Path(paths["markdown"]).read_text(encoding="utf-8")
        assert "# Persona Memory Transcript" in md
        assert "## arch" in md and "Use Postgres with RLS" in md and "`#db`" in md
        assert "_Exported 3 memories across 2 personas._" in md

        doc = json.loads(Path(paths["json"]).read_text(encoding="utf-8"))
        assert doc["schema"] == SCHEMA
        assert [e["content"] for e in doc["personas"]["arch"]] == [
            "Use Postgres with RLS",
            "Split services by domain",
        ]

        store2 = PersonaMemoryStore(tmp_path / "mem2.db")
        report = import_json(store2, json.dumps(doc))
        assert report.imported == 3 and report.replaced == 0
        got = store2.query_memories("arch", limit=10)
        assert len(got) == 2
        top = [m for m in got if m["content"] == "Use Postgres with RLS"][0]
        assert top["tags"] == ["db", "security"]
        assert abs(top["created_at"] - 1000.0) < 1e-6

        # Duplicate skipping on a second merge
        again = import_json(store2, doc, skip_duplicates=True)
        assert again.imported == 0 and again.skipped == 3
        assert len(store2.query_memories("arch", limit=10)) == 2

        # Replace clears persona memories first
        repl = import_json(store2, {"schema": SCHEMA, "personas": {"arch": [{"content": "fresh"}]}}, mode="replace")
        assert repl.replaced == 2 and repl.imported == 1
        assert [m["content"] for m in store2.query_memories("arch", limit=10)] == ["fresh"]

        print("APEX2_011_OK: memory JSON/Markdown export-import verified")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
