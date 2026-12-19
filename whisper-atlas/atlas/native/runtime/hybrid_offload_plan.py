"""Hybrid GPU+CPU layer split planner (auto-fits 4GB/6GB/8GB VRAM) for Whisper ATLAS v3.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class LayerOffloadPlan:
    total_layers: int
    gpu_layers: int
    cpu_layers: int
    vram_budget_mb: float
    estimated_vram_mb: float
    estimated_ram_mb: float
    fits_vram: bool


def plan_hybrid_offload(
    total_layers: int,
    per_layer_mb: float,
    vram_budget_mb: float,
    kv_cache_mb: float = 512.0,
    overhead_mb: float = 384.0,
) -> LayerOffloadPlan:
    if total_layers <= 0:
        raise ValueError("total_layers must be > 0")
    if per_layer_mb <= 0:
        raise ValueError("per_layer_mb must be > 0")
    if vram_budget_mb <= 0:
        raise ValueError("vram_budget_mb must be > 0")

    usable_vram = max(0.0, float(vram_budget_mb) - float(kv_cache_mb) - float(overhead_mb))
    max_gpu_layers = int(usable_vram // float(per_layer_mb))
    gpu_layers = max(0, min(int(total_layers), max_gpu_layers))
    cpu_layers = int(total_layers) - gpu_layers

    est_vram = round(gpu_layers * float(per_layer_mb) + float(kv_cache_mb) + float(overhead_mb), 2)
    est_ram = round(cpu_layers * float(per_layer_mb), 2)
    fits = est_vram <= float(vram_budget_mb)

    return LayerOffloadPlan(
        total_layers=int(total_layers),
        gpu_layers=gpu_layers,
        cpu_layers=cpu_layers,
        vram_budget_mb=float(vram_budget_mb),
        estimated_vram_mb=est_vram,
        estimated_ram_mb=est_ram,
        fits_vram=fits,
    )


def auto_fit_presets(
    total_layers: int,
    per_layer_mb: float,
    kv_cache_mb: float = 512.0,
) -> Dict[str, LayerOffloadPlan]:
    return {
        "4GB": plan_hybrid_offload(total_layers, per_layer_mb, 4096.0, kv_cache_mb=kv_cache_mb),
        "6GB": plan_hybrid_offload(total_layers, per_layer_mb, 6144.0, kv_cache_mb=kv_cache_mb),
        "8GB": plan_hybrid_offload(total_layers, per_layer_mb, 8192.0, kv_cache_mb=kv_cache_mb),
    }


def main() -> int:
    # 32-layer 7B/8B model at ~180 MB/layer (~5.76 GB weights)
    presets = auto_fit_presets(total_layers=32, per_layer_mb=180.0, kv_cache_mb=512.0)

    p4 = presets["4GB"]
    assert p4.fits_vram is True
    assert p4.gpu_layers == 17  # (4096 - 512 - 384) // 180 = 3200 // 180 = 17
    assert p4.cpu_layers == 15

    p6 = presets["6GB"]
    assert p6.fits_vram is True
    assert p6.gpu_layers == 29  # (6144 - 896) // 180 = 5248 // 180 = 29
    assert p6.cpu_layers == 3

    p8 = presets["8GB"]
    assert p8.fits_vram is True
    assert p8.gpu_layers == 32
    assert p8.cpu_layers == 0

    print("PASS: ATLAS3-061-R2 hybrid_offload_plan verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
