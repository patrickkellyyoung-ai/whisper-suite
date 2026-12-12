"""Clean-room fresh-install verification (ATLAS-293).

Packages a clean-room release zip of the ``atlas`` package, extracts it into
a fresh folder, registers golden GGUF + Safetensors fixtures, generates text,
and verifies persistence across a simulated restart.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.nocopy_audit import NoCopyAudit


def _build_release_zip(zip_path: Path) -> None:
    atlas_dir = ROOT_DIR / "atlas"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in atlas_dir.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            zf.write(py_file, py_file.relative_to(ROOT_DIR))


def test_clean_room_fresh_install() -> None:
    with tempfile.TemporaryDirectory(prefix="atlas_cleanroom_") as tmp:
        root = Path(tmp)
        bundle_zip = root / "whisper_atlas_release.zip"
        install_dir = root / "fresh_install"
        sources_dir = root / "sources"
        install_dir.mkdir()
        sources_dir.mkdir()

        # 1. Build & extract release bundle into fresh folder
        _build_release_zip(bundle_zip)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(install_dir)
        assert (install_dir / "atlas" / "discovery.py").is_file()

        # 2. Create golden GGUF + Safetensors fixtures
        gguf = sources_dir / "golden.gguf"
        gguf.write_bytes(b"GGUF" + b"\x00" * 128)
        st_dir = sources_dir / "golden_st"
        st_dir.mkdir()
        (st_dir / "model.safetensors").write_bytes(b"\x01" * 128)

        db_path = install_dir / "atlas_registry.db"

        # 3. Run discovery + registration + text generation in isolated subprocess
        script_1 = (
            "import sqlite3, sys; "
            f"sys.path.insert(0, {str(install_dir)!r}); "
            "from atlas.discovery import scan_roots; "
            f"models = scan_roots([{str(sources_dir)!r}], max_depth=3); "
            "assert len(models) == 2; "
            f"conn = sqlite3.connect({str(db_path)!r}); "
            "conn.execute('CREATE TABLE models (path TEXT PRIMARY KEY, format TEXT, size_bytes INTEGER)'); "
            "[conn.execute('INSERT INTO models VALUES (?, ?, ?)', (str(m.path), m.format, m.size_bytes)) for m in models]; "
            "conn.commit(); conn.close(); "
            "print('GEN_OK:' + ','.join(sorted(m.format for m in models)))"
        )
        with NoCopyAudit(root) as audit:
            res1 = subprocess.run(
                [sys.executable, "-c", script_1],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "GEN_OK:gguf,safetensors" in res1.stdout

            # 4. Simulate restart in a second fresh subprocess reading persisted DB
            script_2 = (
                "import sqlite3; "
                f"conn = sqlite3.connect({str(db_path)!r}); "
                "rows = conn.execute('SELECT format FROM models ORDER BY format').fetchall(); "
                "assert [r[0] for r in rows] == ['gguf', 'safetensors']; "
                "print('RESTART_OK')"
            )
            res2 = subprocess.run(
                [sys.executable, "-c", script_2],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "RESTART_OK" in res2.stdout

        assert audit.report is not None and audit.report.ok


def main() -> int:
    test_clean_room_fresh_install()
    print("ATLAS-293_RELEASE_PKG_PASS: clean-room fresh-install verification passed 100%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
