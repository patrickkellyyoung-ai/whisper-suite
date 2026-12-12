"""Registry export/import (metadata only) for Whisper ATLAS (ATLAS-026).

Writes a JSON backup of every registered model and its profile bindings. The
backup holds only canonical path REFERENCES and lightweight metadata; model
weights are never embedded or copied. Import restores the same rows (same
model_id, alias, fingerprint, profiles) into a registry, and reports which
referenced sources are currently missing on disk without touching them.

API:
    export_registry(registry, out_path=None) -> dict      # optionally writes JSON file
    import_registry(registry, source, on_conflict="skip") -> ImportReport
        source: dict, JSON string, or path to a JSON file
        on_conflict: "skip" | "replace" | "error"

Pass token on self-test: ATLAS-026 PASS
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Union

try:  # package import (normal) or direct script run
    from atlas.registry import ModelRegistry
except ImportError:  # pragma: no cover - direct execution fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from atlas.registry import ModelRegistry

FORMAT_NAME = "atlas-registry-backup"
FORMAT_VERSION = 1
MAX_BACKUP_BYTES = 64 * 1024 * 1024  # a metadata backup should never approach weight size


class RegistryIOError(Exception):
    """Raised on malformed backups or conflict=error collisions."""


@dataclass
class ImportReport:
    models_imported: int = 0
    models_skipped: int = 0
    models_replaced: int = 0
    profiles_imported: int = 0
    missing_sources: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"imported={self.models_imported} replaced={self.models_replaced} "
            f"skipped={self.models_skipped} profiles={self.profiles_imported} "
            f"missing_sources={len(self.missing_sources)}"
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def export_registry(registry: ModelRegistry, out_path: Union[str, os.PathLike, None] = None) -> Dict[str, Any]:
    """Return (and optionally write) a metadata-only backup of the registry."""
    models: List[Dict[str, Any]] = []
    with closing(registry._connect()) as con:
        rows = con.execute("SELECT * FROM models ORDER BY registered_at ASC, model_id ASC").fetchall()
        bindings = con.execute(
            "SELECT model_id, profile_name, config_json, attached_at FROM profile_bindings "
            "ORDER BY model_id, profile_name"
        ).fetchall()
    by_model: Dict[str, List[Dict[str, Any]]] = {}
    for b in bindings:
        by_model.setdefault(b["model_id"], []).append(
            {
                "profile_name": b["profile_name"],
                "config": json.loads(b["config_json"]),
                "attached_at": b["attached_at"],
            }
        )
    for r in rows:
        models.append(
            {
                "model_id": r["model_id"],
                "alias": r["alias"],
                "canonical_path": r["canonical_path"],  # reference only
                "model_format": r["model_format"],
                "is_dir": bool(r["is_dir"]),
                "total_bytes": r["total_bytes"],
                "file_count": r["file_count"],
                "fingerprint": r["fingerprint"],
                "registered_at": r["registered_at"],
                "metadata": json.loads(r["metadata_json"]),
                "profiles": by_model.get(r["model_id"], []),
            }
        )
    doc = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "exported_at": _now(),
        "weights_embedded": False,
        "models": models,
    }
    if out_path is not None:
        text = json.dumps(doc, indent=2, sort_keys=True)
        if len(text.encode("utf-8")) > MAX_BACKUP_BYTES:
            raise RegistryIOError("backup unexpectedly large; refusing to write")
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return doc


def _load_source(source: Union[dict, str, os.PathLike]) -> Dict[str, Any]:
    if isinstance(source, dict):
        return source
    text: str
    if isinstance(source, os.PathLike) or (isinstance(source, str) and not source.lstrip().startswith("{")):
        p = Path(source)
        if not p.is_file():
            raise RegistryIOError(f"backup file not found: {p}")
        if p.stat().st_size > MAX_BACKUP_BYTES:
            raise RegistryIOError("backup file too large to be a metadata backup")
        text = p.read_text(encoding="utf-8")
    else:
        text = source  # JSON string
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RegistryIOError(f"backup is not valid JSON: {exc}") from exc
    return doc


_REQUIRED_MODEL_KEYS = (
    "model_id", "alias", "canonical_path", "model_format", "is_dir",
    "total_bytes", "file_count", "fingerprint", "registered_at",
)


def _validate(doc: Any) -> None:
    if not isinstance(doc, dict) or doc.get("format") != FORMAT_NAME:
        raise RegistryIOError("not an atlas registry backup")
    if doc.get("version") != FORMAT_VERSION:
        raise RegistryIOError(f"unsupported backup version: {doc.get('version')!r}")
    if not isinstance(doc.get("models"), list):
        raise RegistryIOError("backup 'models' must be a list")
    for i, m in enumerate(doc["models"]):
        if not isinstance(m, dict):
            raise RegistryIOError(f"model entry {i} is not an object")
        missing = [k for k in _REQUIRED_MODEL_KEYS if k not in m]
        if missing:
            raise RegistryIOError(f"model entry {i} missing keys: {missing}")


def import_registry(
    registry: ModelRegistry,
    source: Union[dict, str, os.PathLike],
    on_conflict: str = "skip",
) -> ImportReport:
    """Restore models and profile bindings from a backup. All-or-nothing."""
    if on_conflict not in ("skip", "replace", "error"):
        raise ValueError("on_conflict must be 'skip', 'replace' or 'error'")
    doc = _load_source(source)
    _validate(doc)
    rep = ImportReport()
    con = registry._connect()
    try:
        con.execute("BEGIN")
        for m in doc["models"]:
            existing = con.execute(
                "SELECT model_id FROM models WHERE model_id = ? OR alias = ? OR canonical_path = ?",
                (m["model_id"], m["alias"], m["canonical_path"]),
            ).fetchall()
            if existing:
                if on_conflict == "error":
                    raise RegistryIOError(f"conflict importing alias {m['alias']!r}")
                if on_conflict == "skip":
                    rep.models_skipped += 1
                    continue
                for row in existing:  # replace
                    con.execute("DELETE FROM profile_bindings WHERE model_id = ?", (row["model_id"],))
                    con.execute("DELETE FROM models WHERE model_id = ?", (row["model_id"],))
                rep.models_replaced += 1
            else:
                rep.models_imported += 1
            con.execute(
                "INSERT INTO models (model_id, alias, canonical_path, model_format, is_dir, total_bytes, "
                "file_count, fingerprint, registered_at, metadata_json) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    m["model_id"], m["alias"], m["canonical_path"], m["model_format"],
                    1 if m["is_dir"] else 0, int(m["total_bytes"]), int(m["file_count"]),
                    m["fingerprint"], m["registered_at"], json.dumps(m.get("metadata", {})),
                ),
            )
            for prof in m.get("profiles", []):
                con.execute(
                    "INSERT OR REPLACE INTO profile_bindings (model_id, profile_name, config_json, attached_at) "
                    "VALUES (?,?,?,?)",
                    (
                        m["model_id"], prof["profile_name"],
                        json.dumps(prof.get("config", {}), sort_keys=True),
                        prof.get("attached_at", _now()),
                    ),
                )
                rep.profiles_imported += 1
            if not os.path.exists(m["canonical_path"]):
                rep.missing_sources.append(m["canonical_path"])
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()
    return rep


def _snapshot(model_registry: ModelRegistry):
    out = {}
    for m in model_registry.list_models():
        out[m.model_id] = (m.alias, m.canonical_path, m.model_format, m.is_dir, m.total_bytes,
                           m.file_count, m.fingerprint, json.dumps(m.metadata, sort_keys=True),
                           json.dumps(model_registry.profiles_for(m.model_id), sort_keys=True))
    return out


def _selftest() -> int:
    failures: List[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        ext = root / "external"
        ext.mkdir()
        gguf = ext / "tiny.gguf"
        gguf.write_bytes(b"GGUF" + os.urandom(200_000))
        st = ext / "base_st"
        st.mkdir()
        (st / "config.json").write_text("{}", encoding="utf-8")
        (st / "model.safetensors").write_bytes(os.urandom(100_000))

        src = ModelRegistry(str(root / "a" / "src.db"))
        m1 = src.register_model(str(gguf), alias="tiny", metadata={"owner": "clara"})
        m2 = src.register_model(str(st), alias="base")
        src.attach_profile("tiny", "fast", {"threads": 4})
        src.attach_profile("tiny", "safe", {"threads": 1})
        src.attach_profile("base", "default", {"dtype": "f16"})

        backup = root / "backup" / "registry.json"
        doc = export_registry(src, backup)
        check("export writes json file", backup.is_file() and doc["weights_embedded"] is False)
        check("backup is metadata-only (tiny vs 300KB weights)", backup.stat().st_size < 20_000)
        raw = backup.read_bytes()
        check("backup contains no weight bytes", b"GGUF\x00" not in raw and doc["models"][0]["canonical_path"].endswith(("tiny.gguf", "base_st")))
        check("backup references both models + 3 profiles",
              len(doc["models"]) == 2 and sum(len(m["profiles"]) for m in doc["models"]) == 3)

        # Round trip into a brand-new registry.
        dst = ModelRegistry(str(root / "b" / "dst.db"))
        rep = import_registry(dst, backup)
        check("round-trip restores all models and profiles",
              rep.models_imported == 2 and rep.profiles_imported == 3 and _snapshot(src) == _snapshot(dst))
        check("restored ids preserved", dst.get_model(m1.model_id) is not None and dst.get_model("base").model_id == m2.model_id)
        check("import reports no missing sources", rep.missing_sources == [])
        check("import copied 0 weight bytes",
              sorted(p.name for p in (root / "b").rglob("*") if p.is_file() and not p.name.startswith("dst.db")) == [])

        # Idempotence / conflicts.
        rep2 = import_registry(dst, backup, on_conflict="skip")
        check("re-import with skip is a no-op", rep2.models_skipped == 2 and rep2.models_imported == 0 and _snapshot(src) == _snapshot(dst))
        rep3 = import_registry(dst, doc, on_conflict="replace")
        check("replace re-imports cleanly", rep3.models_replaced == 2 and _snapshot(src) == _snapshot(dst))
        try:
            import_registry(dst, backup, on_conflict="error")
            check("on_conflict=error raises", False)
        except RegistryIOError:
            check("on_conflict=error raises", True)

        # Missing source is reported, not fatal; source files untouched.
        fresh = ModelRegistry(str(root / "c" / "fresh.db"))
        doc2 = json.loads(json.dumps(doc))
        doc2["models"][0]["canonical_path"] = str(root / "gone" / "vanished.gguf")
        rep4 = import_registry(fresh, doc2)
        check("missing source reported", len(rep4.missing_sources) == 1)
        check("source weights untouched", gguf.stat().st_size == 200_004 and (st / "model.safetensors").stat().st_size == 100_000)

        # Malformed input and atomicity.
        for label, bad in (
            ("garbage json", "{not json"),
            ("wrong format", {"format": "x", "version": 1, "models": []}),
            ("wrong version", {"format": FORMAT_NAME, "version": 99, "models": []}),
            ("model missing keys", {"format": FORMAT_NAME, "version": 1, "models": [{"alias": "a"}]}),
        ):
            try:
                import_registry(ModelRegistry(str(root / "d" / "bad.db")), bad)
                check(f"rejects {label}", False)
            except RegistryIOError:
                check(f"rejects {label}", True)
        try:
            import_registry(ModelRegistry(str(root / "d" / "x.db")), root / "nope.json")
            check("rejects missing file", False)
        except RegistryIOError:
            check("rejects missing file", True)

        atomic = ModelRegistry(str(root / "e" / "atomic.db"))
        broken = json.loads(json.dumps(doc))
        broken["models"].append({**broken["models"][0], "model_id": "mdl_dupe", "alias": broken["models"][0]["alias"]})
        try:
            import_registry(atomic, broken, on_conflict="error")
        except RegistryIOError:
            pass
        check("failed import rolls back fully", atomic.list_models() == [])

    if failures:
        print(f"ATLAS-026 FAIL: {failures}")
        return 1
    print("ATLAS-026 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
