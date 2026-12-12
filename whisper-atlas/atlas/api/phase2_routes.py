"""ATLAS-424: `/v1/atlas/models/{id}/plan` & `/compat` API endpoints."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.compat import ModelFacts, evaluate
from atlas.arch.phase2_registry import register_phase2_architectures
from atlas.registry import ModelRegistry


class Phase2Routes:
    """Handlers for `/v1/atlas/models/{id}/compat` and `/v1/atlas/models/{id}/plan`."""

    def __init__(self, registry: Optional[ModelRegistry] = None) -> None:
        self.registry = registry or ModelRegistry()
        self.arch_reg = register_phase2_architectures()

    def get_compat(self, model_id: str) -> Dict[str, Any]:
        m = self.registry.get_model(model_id)
        if m is None:
            raise KeyError(f"Model not found: {model_id}")
        arch = str(m.metadata.get("architecture", "llama"))
        dtypes = tuple(m.metadata.get("dtypes", ["F32"]))
        facts = ModelFacts(
            model_id=m.model_id,
            format=m.model_format,
            discovered=True,
            parsed=True,
            architecture=arch,
            tensor_dtypes=dtypes,
            backend="cpu",
        )
        ev = evaluate(
            facts,
            supported_architectures=tuple(self.arch_reg.list_architectures()),
            supported_dtypes=("F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_K", "Q6_K", "IQ4_NL"),
            supported_backends=("cpu", "torch_cuda", "native_cuda"),
        )
        return ev.to_dict()

    def get_plan(self, model_id: str, gpu0_vram_mb: int = 8192, gpu1_vram_mb: int = 8192) -> Dict[str, Any]:
        m = self.registry.get_model(model_id)
        if m is None:
            raise KeyError(f"Model not found: {model_id}")
        total_layers = int(m.metadata.get("n_layers", 32))
        arch = str(m.metadata.get("architecture", "llama"))
        desc = self.arch_reg.resolve(arch)

        # Split layers across GPU0, GPU1, and CPU
        gpu0_layers = min(total_layers // 2, max(0, gpu0_vram_mb // 256))
        gpu1_layers = min(total_layers - gpu0_layers, max(0, gpu1_vram_mb // 256))
        cpu_layers = total_layers - gpu0_layers - gpu1_layers

        return {
            "model_id": m.model_id,
            "architecture": arch,
            "is_moe": desc.is_moe,
            "total_layers": total_layers,
            "placement": {
                "gpu0_layers": gpu0_layers,
                "gpu1_layers": gpu1_layers,
                "cpu_layers": cpu_layers,
            },
            "moe_telemetry": {
                "enabled": desc.is_moe,
                "n_experts": int(m.metadata.get("n_experts", 0)),
            },
        }
