"""ATLAS-424: Test /v1/atlas/models/{id}/compat and /plan endpoints."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.phase2_routes import Phase2Routes
from atlas.registry import ModelRegistry


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp = Path(tmpdir)
        gguf = tmp / "deepseek2.gguf"
        gguf.write_bytes(b"GGUF" + b"\x00" * 252)

        reg = ModelRegistry(db_path=str(tmp / "reg.db"))
        m = reg.register_model(
            str(gguf),
            alias="ds2-lite",
            metadata={"architecture": "deepseek2", "dtypes": ["Q4_K"], "n_layers": 28, "n_experts": 64},
        )
        routes = Phase2Routes(registry=reg)

        compat = routes.get_compat(m.model_id)
        assert compat["model_id"] == m.model_id
        assert isinstance(compat["reached"], str) and compat["reached"] in ("BACKEND_SUPPORTED", "INFERENCE_VERIFIED")

        plan = routes.get_plan(m.model_id)
        assert plan["is_moe"] is True
        assert plan["moe_telemetry"]["n_experts"] == 64
        p = plan["placement"]
        assert p["gpu0_layers"] + p["gpu1_layers"] + p["cpu_layers"] == 28

    print("ATLAS-424 PASS: /compat and /plan endpoints returned accurate JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
