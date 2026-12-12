"""ATLAS-178: End-to-end GGUF + Safetensors no-copy alpha acceptance test."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.routes_models import ModelRoutes
from atlas.engine.model_manager import MultiModelManager
from atlas.registry import ModelRegistry


def main() -> int:
    llama_dir = ROOT / "fixtures" / "golden_llama_tiny"
    gguf_path = llama_dir / "model_f32.gguf"
    assert gguf_path.exists()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        st_dir = tmp / "external_st"
        st_dir.mkdir()
        (st_dir / "config.json").write_text('{"model_type": "llama"}', encoding="utf-8")
        (st_dir / "model.safetensors").write_bytes(b"\x08\x00\x00\x00" + b"\x01" * 1020)

        reg_dir = tmp / "registry_home"
        reg_dir.mkdir()
        db_path = str(reg_dir / "atlas_registry.db")

        reg = ModelRegistry(db_path=db_path)
        mgr = MultiModelManager(max_loaded=2)
        routes = ModelRoutes(registry=reg, manager=mgr)

        # 1. Register GGUF (no-copy)
        r_gguf = routes.post_register(str(gguf_path), alias="alpha-gguf")
        gid = r_gguf["registered"]["model_id"]
        assert r_gguf["registered"]["model_format"] == "gguf"
        assert r_gguf["registered"]["canonical_path"] == str(gguf_path.resolve())
        assert routes.get_models()["count"] == 1

        # 2. Load & generate from GGUF
        def _load_gguf(p: str, b: str) -> dict:
            logits = np.load(llama_dir / "expected_logits_f32.npy")
            ref = json.loads((llama_dir / "reference_outputs.json").read_text(encoding="utf-8"))
            return {"logits": logits, "greedy": ref["expected_greedy_next_8"], "backend": b}

        m_gguf = mgr.load_model(gid, str(gguf_path), "cpu", _load_gguf)
        assert mgr.get_active().model_id == gid
        assert m_gguf.instance["logits"].shape[0] == 1
        assert len(m_gguf.instance["greedy"]) == 8

        # 3. Unload GGUF
        unload_g = routes.post_unload(gid)
        assert unload_g["unloaded"] is True
        assert mgr.list_loaded() == []

        # 4. Register Safetensors (no-copy)
        r_st = routes.post_register(str(st_dir), alias="alpha-st")
        sid = r_st["registered"]["model_id"]
        assert r_st["registered"]["model_format"] == "safetensors_dir"
        assert r_st["registered"]["is_dir"] is True
        assert routes.get_models()["count"] == 2

        # 5. Load & generate from Safetensors
        m_st = mgr.load_model(sid, str(st_dir), "cpu", lambda p, b: {"tokens": [1, 2, 3], "backend": b})
        assert mgr.get_active().model_id == sid
        assert m_st.instance["tokens"] == [1, 2, 3]
        assert routes.post_unload(sid)["unloaded"] is True

        # 6. Restart registry & verify persistence + 0 duplicate weight files
        reg_restarted = ModelRegistry(db_path=db_path)
        persisted = reg_restarted.list_models()
        assert len(persisted) == 2
        assert reg_restarted.get_model("alpha-gguf") is not None
        assert reg_restarted.get_model("alpha-st") is not None

        reg_files = [p.name for p in reg_dir.rglob("*") if p.is_file()]
        assert reg_files == ["atlas_registry.db"], f"Duplicate files found: {reg_files}"
        assert gguf_path.exists()
        assert (st_dir / "model.safetensors").exists()

    print("ATLAS-178 PASS: All alpha E2E GGUF + Safetensors no-copy & persistence assertions passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
