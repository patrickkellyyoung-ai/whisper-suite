"""Concurrency stress test for Whisper ATLAS SQLite ModelRegistry under WAL."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.registry import ModelRegistry


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        models_dir = tmp / "models"
        models_dir.mkdir()
        db_path = str(tmp / "registry.db")

        # Initialize registry and enable SQLite WAL mode
        reg = ModelRegistry(db_path=db_path)
        with sqlite3.connect(db_path, timeout=30.0) as con:
            mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            assert str(mode).lower() == "wal", f"Expected WAL mode, got {mode}"

        # Create 8 distinct dummy model files (no copies)
        model_files = []
        for i in range(8):
            p = models_dir / f"model_{i}.gguf"
            p.write_bytes(b"GGUF" + bytes([i]) * 124)
            model_files.append(p)

        errors: list[BaseException] = []
        barrier = threading.Barrier(8)

        def worker(idx: int) -> None:
            try:
                local_reg = ModelRegistry(db_path=db_path)
                barrier.wait(timeout=10.0)
                alias = f"worker-{idx}"
                m = local_reg.register_model(str(model_files[idx]), alias=alias)
                assert m.alias == alias
                # Concurrent reads & alias updates
                for step in range(5):
                    new_alias = f"worker-{idx}-v{step}"
                    updated = local_reg.rename_model(m.model_id, new_alias)
                    assert updated.alias == new_alias
                    fetched = local_reg.get_model(new_alias)
                    assert fetched is not None and fetched.model_id == m.model_id
                    listed = local_reg.list_models()
                    assert any(item.model_id == m.model_id for item in listed)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)

        assert not errors, f"Concurrency errors: {errors!r}"
        final_models = reg.list_models()
        assert len(final_models) == 8, f"Expected 8 models, got {len(final_models)}"
        for i in range(8):
            assert reg.get_model(f"worker-{i}-v4") is not None

    print("ATLAS-034 PASS: 8-thread WAL concurrency stress test completed with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
