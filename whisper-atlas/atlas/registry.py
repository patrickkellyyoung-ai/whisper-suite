"""Reference-based SQLite model registry for Whisper ATLAS.

Stores only canonical file/directory references and lightweight metadata.
Never copies model weight files (0 bytes copied).
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "atlas_registry.db"
)


@dataclass
class RegisteredModel:
    model_id: str
    alias: str
    canonical_path: str
    model_format: str
    is_dir: bool
    total_bytes: int
    file_count: int
    fingerprint: str
    registered_at: str
    metadata: Dict[str, Any]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _detect_format(path: Path) -> str:
    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".gguf":
            return "gguf"
        if suffix == ".safetensors":
            return "safetensors"
        return suffix.lstrip(".") or "file"
    if path.is_dir():
        has_safetensors = any(p.suffix.lower() == ".safetensors" for p in path.rglob("*"))
        if has_safetensors:
            return "safetensors_dir"
        has_gguf = any(p.suffix.lower() == ".gguf" for p in path.rglob("*"))
        if has_gguf:
            return "gguf_dir"
        return "directory"
    return "unknown"


def _compute_stats_and_fingerprint(path: Path) -> tuple[int, int, str]:
    """Compute total size, file count, and a lightweight metadata fingerprint.

    Reads at most the first 4096 bytes of the primary file for fingerprinting;
    never copies or duplicates model weights.
    """
    hasher = hashlib.sha256()
    total_bytes = 0
    file_count = 0

    if path.is_file():
        st = path.stat()
        total_bytes = st.st_size
        file_count = 1
        hasher.update(f"{path.name}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))
        with path.open("rb") as f:
            hasher.update(f.read(4096))
    elif path.is_dir():
        entries = sorted(p for p in path.rglob("*") if p.is_file())
        file_count = len(entries)
        for p in entries:
            st = p.stat()
            total_bytes += st.st_size
            rel = p.relative_to(path).as_posix()
            hasher.update(f"{rel}:{st.st_size}:{st.st_mtime_ns}".encode("utf-8"))

    return total_bytes, file_count, hasher.hexdigest()[:16]


class ModelRegistry:
    """SQLite-backed reference-only model registry."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        with closing(self._connect()) as con:
            with con:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS models (
                        model_id TEXT PRIMARY KEY,
                        alias TEXT UNIQUE NOT NULL,
                        canonical_path TEXT UNIQUE NOT NULL,
                        model_format TEXT NOT NULL,
                        is_dir INTEGER NOT NULL,
                        total_bytes INTEGER NOT NULL,
                        file_count INTEGER NOT NULL,
                        fingerprint TEXT NOT NULL,
                        registered_at TEXT NOT NULL,
                        metadata_json TEXT NOT NULL
                    )
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS profile_bindings (
                        model_id TEXT NOT NULL,
                        profile_name TEXT NOT NULL,
                        config_json TEXT NOT NULL,
                        attached_at TEXT NOT NULL,
                        PRIMARY KEY (model_id, profile_name)
                    )
                    """
                )

    def register_model(
        self,
        path: str,
        alias: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RegisteredModel:
        """Register an external model file or directory by canonical reference."""
        raw_path = Path(path)
        if not raw_path.exists():
            raise FileNotFoundError(f"Model path does not exist: {path}")

        canonical = str(raw_path.resolve())
        canon_path = Path(canonical)
        resolved_alias = alias or canon_path.stem or canon_path.name
        model_format = _detect_format(canon_path)
        is_dir = canon_path.is_dir()
        total_bytes, file_count, fingerprint = _compute_stats_and_fingerprint(canon_path)
        model_id = f"mdl_{uuid.uuid4().hex[:12]}"
        registered_at = _utc_now_iso()
        meta = dict(metadata or {})

        with closing(self._connect()) as con:
            with con:
                con.execute(
                    """
                    INSERT INTO models (
                        model_id, alias, canonical_path, model_format, is_dir,
                        total_bytes, file_count, fingerprint, registered_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        model_id,
                        resolved_alias,
                        canonical,
                        model_format,
                        1 if is_dir else 0,
                        total_bytes,
                        file_count,
                        fingerprint,
                        registered_at,
                        json.dumps(meta),
                    ),
                )

        return RegisteredModel(
            model_id=model_id,
            alias=resolved_alias,
            canonical_path=canonical,
            model_format=model_format,
            is_dir=is_dir,
            total_bytes=total_bytes,
            file_count=file_count,
            fingerprint=fingerprint,
            registered_at=registered_at,
            metadata=meta,
        )

    def get_model(self, alias_or_id: str) -> Optional[RegisteredModel]:
        with closing(self._connect()) as con:
            row = con.execute(
                "SELECT * FROM models WHERE alias = ? OR model_id = ?",
                (alias_or_id, alias_or_id),
            ).fetchone()
        if not row:
            return None
        return RegisteredModel(
            model_id=row["model_id"],
            alias=row["alias"],
            canonical_path=row["canonical_path"],
            model_format=row["model_format"],
            is_dir=bool(row["is_dir"]),
            total_bytes=row["total_bytes"],
            file_count=row["file_count"],
            fingerprint=row["fingerprint"],
            registered_at=row["registered_at"],
            metadata=json.loads(row["metadata_json"]),
        )

    def search_models(
        self,
        model_format: Optional[str] = None,
        architecture: Optional[str] = None,
        availability: Optional[str] = None,
        max_estimated_ram: Optional[int] = None,
    ) -> List[RegisteredModel]:
        """Return the exact subset matching every supplied filter.

        architecture is read from metadata. estimated RAM is
        metadata['estimated_ram_bytes'] when set, otherwise total_bytes.
        availability is AVAILABLE when the canonical path still exists,
        otherwise MISSING. A None filter is not applied.
        """
        if availability is not None and availability not in ("AVAILABLE", "MISSING"):
            raise ValueError("availability must be AVAILABLE or MISSING")
        if max_estimated_ram is not None and max_estimated_ram < 0:
            raise ValueError("max_estimated_ram must be >= 0")
        matched: List[RegisteredModel] = []
        for model in self.list_models():
            if model_format is not None and model.model_format != model_format:
                continue
            arch = (model.metadata or {}).get("architecture")
            if architecture is not None and arch != architecture:
                continue
            exists = Path(model.canonical_path).exists()
            state = "AVAILABLE" if exists else "MISSING"
            if availability is not None and state != availability:
                continue
            ram = (model.metadata or {}).get("estimated_ram_bytes", model.total_bytes)
            if max_estimated_ram is not None and int(ram) > max_estimated_ram:
                continue
            matched.append(model)
        return matched

    def list_models(self) -> List[RegisteredModel]:
        with closing(self._connect()) as con:
            rows = con.execute("SELECT * FROM models ORDER BY registered_at ASC").fetchall()
        return [
            RegisteredModel(
                model_id=r["model_id"],
                alias=r["alias"],
                canonical_path=r["canonical_path"],
                model_format=r["model_format"],
                is_dir=bool(r["is_dir"]),
                total_bytes=r["total_bytes"],
                file_count=r["file_count"],
                fingerprint=r["fingerprint"],
                registered_at=r["registered_at"],
                metadata=json.loads(r["metadata_json"]),
            )
            for r in rows
        ]

    def attach_profile(
        self,
        alias_or_id: str,
        profile_name: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Attach a named execution profile to one registered model record.

        Only a SQLite row is written. The model's source path is never opened for writing.
        """
        model = self.get_model(alias_or_id)
        if model is None:
            raise KeyError(f"no registered model: {alias_or_id}")
        if not profile_name:
            raise ValueError("profile_name must be non-empty")
        with self._connect() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO profile_bindings
                    (model_id, profile_name, config_json, attached_at)
                VALUES (?, ?, ?, ?)
                """,
                (model.model_id, profile_name, json.dumps(config or {}, sort_keys=True), _utc_now_iso()),
            )
            con.commit()

    def profiles_for(self, alias_or_id: str) -> Dict[str, Dict[str, Any]]:
        """Return {profile_name: config} for a registered model."""
        model = self.get_model(alias_or_id)
        if model is None:
            raise KeyError(f"no registered model: {alias_or_id}")
        with self._connect() as con:
            rows = con.execute(
                "SELECT profile_name, config_json FROM profile_bindings WHERE model_id = ? ORDER BY profile_name",
                (model.model_id,),
            ).fetchall()
        return {r["profile_name"]: json.loads(r["config_json"]) for r in rows}

    def unregister_model(self, alias_or_id: str) -> bool:
        """Remove a model entry from SQLite only; never deletes source files on disk."""
        with self._connect() as con:
            cur = con.execute(
                "DELETE FROM models WHERE model_id = ? OR alias = ?",
                (alias_or_id, alias_or_id),
            )
            con.commit()
            return cur.rowcount > 0

    def rename_model(self, alias_or_id: str, alias: str) -> RegisteredModel:
        """Update a model's alias in SQLite only."""
        if not alias or not alias.strip():
            raise ValueError("Alias must be a non-empty string")
        with self._connect() as con:
            cur = con.execute(
                "UPDATE models SET alias = ? WHERE model_id = ? OR alias = ?",
                (alias, alias_or_id, alias_or_id),
            )
            con.commit()
            if cur.rowcount == 0:
                raise KeyError(f"Model not found: {alias_or_id}")
        updated = self.get_model(alias)
        assert updated is not None
        return updated


def register_model(
    path: str,
    alias: Optional[str] = None,
    db_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> RegisteredModel:
    """Convenience function to register a model by canonical reference."""
    registry = ModelRegistry(db_path=db_path)
    return registry.register_model(path=path, alias=alias, metadata=metadata)


def unregister_model(alias_or_id: str, db_path: Optional[str] = None) -> bool:
    """Convenience function to unregister a model from SQLite only."""
    registry = ModelRegistry(db_path=db_path)
    return registry.unregister_model(alias_or_id)


def rename_model(
    alias_or_id: str, alias: str, db_path: Optional[str] = None
) -> RegisteredModel:
    """Convenience function to rename a model's alias in SQLite only."""
    registry = ModelRegistry(db_path=db_path)
    return registry.rename_model(alias_or_id, alias)


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        ext_dir = Path(tmpdir) / "external_models"
        ext_dir.mkdir()

        gguf_file = ext_dir / "whisper-tiny.gguf"
        gguf_file.write_bytes(b"GGUF" + b"\x00" * 1020)

        st_dir = ext_dir / "whisper-base-safetensors"
        st_dir.mkdir()
        (st_dir / "config.json").write_text('{"model_type": "whisper"}', encoding="utf-8")
        (st_dir / "model.safetensors").write_bytes(b"\x08\x00\x00\x00" + b"\x01" * 2044)

        reg_dir = Path(tmpdir) / "registry_home"
        reg_dir.mkdir()
        db_path = str(reg_dir / "atlas_registry.db")

        m1 = register_model(str(gguf_file), alias="tiny-gguf", db_path=db_path)
        m2 = register_model(str(st_dir), alias="base-st", db_path=db_path)

        assert m1.model_format == "gguf"
        assert m1.total_bytes == 1024
        assert m1.canonical_path == str(gguf_file.resolve())

        assert m2.model_format == "safetensors_dir"
        assert m2.is_dir is True
        assert m2.file_count == 2
        assert m2.canonical_path == str(st_dir.resolve())

        # Verify 0 bytes of model weights were copied into registry_home
        reg_files = [p.name for p in reg_dir.rglob("*") if p.is_file()]
        assert reg_files == ["atlas_registry.db"], f"Unexpected files in registry: {reg_files}"

        reg = ModelRegistry(db_path=db_path)
        assert len(reg.list_models()) == 2
        assert reg.get_model("tiny-gguf") is not None
        assert reg.get_model("base-st") is not None

        llama = ext_dir / "llama-tiny.gguf"
        llama.write_bytes(b"GGUF" + b"\x11" * 200)
        qwen = ext_dir / "qwen-tiny.gguf"
        qwen.write_bytes(b"GGUF" + b"\x22" * 400)
        reg.register_model(
            str(llama),
            alias="llama",
            metadata={"architecture": "llama", "estimated_ram_bytes": 500},
        )
        reg.register_model(
            str(qwen),
            alias="qwen",
            metadata={"architecture": "qwen2", "estimated_ram_bytes": 9000},
        )
        gguf_only = {m.alias for m in reg.search_models(model_format="gguf")}
        assert gguf_only == {"tiny-gguf", "llama", "qwen"}
        llama_only = {m.alias for m in reg.search_models(architecture="llama")}
        assert llama_only == {"llama"}
        small = {m.alias for m in reg.search_models(max_estimated_ram=500)}
        assert small == {"llama"}
        qwen.unlink()
        missing = {m.alias for m in reg.search_models(availability="MISSING")}
        assert missing == {"qwen"}
        still = {
            m.alias
            for m in reg.search_models(model_format="gguf", architecture="llama", availability="AVAILABLE", max_estimated_ram=500)
        }
        assert still == {"llama"}
        assert {m.alias for m in reg.search_models()} == {"tiny-gguf", "base-st", "llama", "qwen"}

        # ATLAS-022: rename_model & unregister_model (SQLite only, 0 source files deleted)
        renamed = reg.rename_model(m1.model_id, "tiny-gguf-v2")
        assert renamed.alias == "tiny-gguf-v2"
        assert reg.get_model("tiny-gguf") is None
        assert reg.get_model("tiny-gguf-v2") is not None

        assert reg.unregister_model(m1.model_id) is True
        assert reg.unregister_model(m1.model_id) is False
        assert reg.get_model(m1.model_id) is None
        assert len(reg.list_models()) == 3
        assert gguf_file.exists(), "Unregistering must never delete source files on disk"
        assert st_dir.exists() and (st_dir / "model.safetensors").exists()

    print("ATLAS-022 PASS: rename_model and unregister_model touch only SQLite; 0 source files deleted.")
    print("PASS filters=5")
    print("ATLAS_027_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
