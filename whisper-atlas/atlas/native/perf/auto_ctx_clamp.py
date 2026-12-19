"""Automatic context-length clamping to available VRAM.

The KV cache grows linearly with context length, so a requested context may not fit in
the memory left after the weights are loaded. This module computes the largest context
that fits and clamps the request to it:

    kv_bytes_per_token = 2 * n_layers * n_kv_heads * head_dim * bytes_per_element
    budget             = free_vram * safety - weight_bytes - fixed_overhead_bytes
    max_ctx            = floor(budget / kv_bytes_per_token)
    effective_ctx      = clamp(requested, min_ctx, min(max_ctx, model_max_ctx))

If even min_ctx does not fit, the clamp refuses rather than returning a context that
will fail at allocation time.

Free VRAM is read from nvidia-smi (WebGPU does not report free memory). It can also be
passed in directly, which is what the tests do.

Deliverable: whisper_atlas/atlas/native/perf/auto_ctx_clamp.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from dataclasses import dataclass

MIB = 1024 * 1024


class ContextFitError(RuntimeError):
    """Even the minimum context does not fit in the available memory."""


@dataclass(frozen=True)
class ModelGeometry:
    n_layers: int
    n_kv_heads: int
    head_dim: int
    weight_bytes: int
    model_max_ctx: int
    kv_bytes_per_element: int = 2  # f16 cache; use 1 for a Q8_0 cache (approximated per element)

    def __post_init__(self):
        for name in ("n_layers", "n_kv_heads", "head_dim", "model_max_ctx", "kv_bytes_per_element"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.weight_bytes < 0:
            raise ValueError("weight_bytes must be non-negative")

    @property
    def kv_bytes_per_token(self) -> int:
        return 2 * self.n_layers * self.n_kv_heads * self.head_dim * self.kv_bytes_per_element


def max_context_for_vram(free_vram: int, geom: ModelGeometry, *, safety: float = 0.9,
                         overhead_bytes: int = 256 * MIB) -> int:
    """Largest context (tokens) that fits in free_vram, ignoring the model max."""
    if free_vram < 0:
        raise ValueError("free_vram must be non-negative")
    if not 0 < safety <= 1:
        raise ValueError("safety must be in (0, 1]")
    budget = int(free_vram * safety) - geom.weight_bytes - overhead_bytes
    if budget <= 0:
        return 0
    return budget // geom.kv_bytes_per_token


def clamp_context(requested: int, free_vram: int, geom: ModelGeometry, *, min_ctx: int = 512,
                  safety: float = 0.9, overhead_bytes: int = 256 * MIB) -> tuple[int, bool]:
    """Return (effective_ctx, clamped). Raises ContextFitError if min_ctx cannot fit."""
    if requested <= 0:
        raise ValueError("requested context must be positive")
    if min_ctx <= 0:
        raise ValueError("min_ctx must be positive")
    fit = max_context_for_vram(free_vram, geom, safety=safety, overhead_bytes=overhead_bytes)
    ceiling = min(fit, geom.model_max_ctx)
    if ceiling < min_ctx:
        raise ContextFitError(
            f"min context {min_ctx} needs {min_ctx * geom.kv_bytes_per_token + geom.weight_bytes + overhead_bytes} "
            f"bytes; only {free_vram} free"
        )
    effective = min(requested, ceiling)
    return effective, effective < requested


def free_vram_bytes_nvidia(gpu_index: int = 0) -> int:
    """Free memory of one NVIDIA GPU, in bytes, from nvidia-smi."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise RuntimeError("nvidia-smi not found")
    out = subprocess.run(
        [exe, "--query-gpu=memory.free", "--format=csv,noheader,nounits", f"--id={gpu_index}"],
        capture_output=True, text=True, check=True, timeout=10,
    ).stdout.strip()
    return int(out.splitlines()[0]) * MIB


def main() -> int:
    """Self-check: a Qwen-sized geometry on 1 GiB free; the clamp must fit the budget."""
    geom = ModelGeometry(n_layers=28, n_kv_heads=4, head_dim=128, weight_bytes=600 * MIB,
                         model_max_ctx=32768)
    ctx, clamped = clamp_context(32768, 1024 * MIB, geom)
    assert clamped and ctx < 32768
    used = ctx * geom.kv_bytes_per_token + geom.weight_bytes + 256 * MIB
    assert used <= int(1024 * MIB * 0.9)
    print("AUTO_CTX_CLAMP_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
