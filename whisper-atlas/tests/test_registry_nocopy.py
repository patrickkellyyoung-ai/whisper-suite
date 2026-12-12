"""No-copy registration proof test (ATLAS-035).

Verifies that registering GGUF and sharded Safetensors models into the
reference-based registry creates zero weight file copies outside the source
directory, using ``atlas.nocopy_audit.NoCopyAudit``.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.discovery import scan_roots
from atlas.nocopy_audit import NoCopyAudit


def test_registration_nocopy() -> None:
    """Wrap GGUF + sharded Safetensors registration with NoCopyAudit."""
    with tempfile.TemporaryDirectory(prefix="atlas_nocopy_reg_") as tmp:
        workspace = Path(tmp)
        sources_dir = workspace / "sources"
        registry_dir = workspace / "registry"
        sources_dir.mkdir()
        registry_dir.mkdir()

        # Create GGUF source
        gguf_dir = sources_dir / "llama"
        gguf_dir.mkdir()
        gguf_file = gguf_dir / "model-q4_0.gguf"
        gguf_file.write_bytes(b"GGUF" + b"\x00" * 128)

        # Create sharded Safetensors source
        st_dir = sources_dir / "qwen_sharded"
        st_dir.mkdir()
        shard1 = st_dir / "model-00001-of-00002.safetensors"
        shard2 = st_dir / "model-00002-of-00002.safetensors"
        shard1.write_bytes(b"\x11" * 64)
        shard2.write_bytes(b"\x22" * 64)
        (st_dir / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": 128},
                    "weight_map": {
                        "layer.0.weight": shard1.name,
                        "layer.1.weight": shard2.name,
                    },
                }
            ),
            encoding="utf-8",
        )

        db_path = registry_dir / "atlas_registry.db"

        with NoCopyAudit(workspace) as audit:
            discovered = scan_roots([sources_dir], max_depth=3)
            assert len(discovered) == 2, f"Expected 2 models, got {len(discovered)}"

            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS models ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "path TEXT UNIQUE NOT NULL, "
                    "format TEXT NOT NULL, "
                    "size_bytes INTEGER NOT NULL)"
                )
                for m in discovered:
                    conn.execute(
                        "INSERT INTO models (path, format, size_bytes) VALUES (?, ?, ?)",
                        (str(m.path), m.format, m.size_bytes),
                    )
                conn.commit()
            finally:
                conn.close()

        assert audit.report is not None
        assert audit.report.ok, f"NoCopyAudit failed: {audit.report}"

        # Confirm zero weight files exist in registry_dir
        reg_files = [p for p in registry_dir.rglob("*") if p.is_file()]
        assert all(p.suffix.lower() not in {".gguf", ".safetensors", ".bin"} for p in reg_files)


def test_nocopy_audit_detects_rogue_copy() -> None:
    """Confirm NoCopyAudit flags a weight file copied outside sources."""
    with tempfile.TemporaryDirectory(prefix="atlas_nocopy_rogue_") as tmp:
        workspace = Path(tmp)
        (workspace / "model.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
        with NoCopyAudit(workspace) as audit:
            (workspace / "copy.gguf").write_bytes(b"GGUF" + b"\x00" * 32)
        assert audit.report is not None
        assert not audit.report.ok, "Expected NoCopyAudit to flag copied weight file"


def main() -> int:
    test_registration_nocopy()
    test_nocopy_audit_detects_rogue_copy()
    print("ATLAS-035_NOCOPY_PASS: zero weight files created outside source directory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
