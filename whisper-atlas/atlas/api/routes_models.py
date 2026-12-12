"""ATLAS-166: ATLAS native model management API routes."""

from __future__ import annotations

import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.engine.model_manager import MultiModelManager
from atlas.registry import ModelRegistry


class ModelRoutes:
    """Handlers for `/api/models*` endpoints backed by SQLite ModelRegistry (no-copy)."""

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        manager: Optional[MultiModelManager] = None,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.manager = manager or MultiModelManager()

    def get_models(self) -> Dict[str, Any]:
        """GET /api/models"""
        models = [asdict(m) for m in self.registry.list_models()]
        return {"models": models, "count": len(models)}

    def post_discover(self, root_dir: str) -> Dict[str, Any]:
        """POST /api/models/discover"""
        base = Path(root_dir)
        if not base.exists() or not base.is_dir():
            return {"discovered": [], "count": 0}
        found: List[Dict[str, Any]] = []
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".gguf", ".safetensors"}:
                found.append({"path": str(p.resolve()), "name": p.name, "bytes": p.stat().st_size})
        return {"discovered": found, "count": len(found)}

    def post_register(
        self,
        path: str,
        alias: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """POST /api/models/register"""
        m = self.registry.register_model(path=path, alias=alias, metadata=metadata)
        return {"registered": asdict(m)}

    def delete_model(self, model_id: str) -> Dict[str, Any]:
        """DELETE /api/models/{id}"""
        self.manager.unload_model(model_id)
        removed = self.registry.unregister_model(model_id)
        return {"deleted": removed, "model_id": model_id}

    def post_unload(self, model_id: str) -> Dict[str, Any]:
        """POST /api/models/{id}/unload"""
        unloaded = self.manager.unload_model(model_id)
        return {"unloaded": unloaded, "model_id": model_id}


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        ext = tmp / "external"
        ext.mkdir()
        gguf = ext / "tiny.gguf"
        gguf.write_bytes(b"GGUF" + b"\x00" * 508)

        reg_dir = tmp / "reg"
        reg_dir.mkdir()
        reg = ModelRegistry(db_path=str(reg_dir / "atlas_registry.db"))
        routes = ModelRoutes(registry=reg)

        disc = routes.post_discover(str(ext))
        assert disc["count"] == 1

        reg_res = routes.post_register(str(gguf), alias="tiny-api")
        mid = reg_res["registered"]["model_id"]
        assert routes.get_models()["count"] == 1

        # Verify no-copy: only sqlite db in reg_dir
        assert [p.name for p in reg_dir.rglob("*") if p.is_file()] == ["atlas_registry.db"]

        unload_res = routes.post_unload(mid)
        assert unload_res["model_id"] == mid

        del_res = routes.delete_model(mid)
        assert del_res["deleted"] is True
        assert routes.get_models()["count"] == 0
        assert gguf.exists(), "Source file must never be deleted"

    print("ATLAS-166 PASS: ModelRoutes API handlers verified against SQLite registry with 0 copies.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
