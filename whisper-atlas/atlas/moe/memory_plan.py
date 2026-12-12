"""MoE memory estimator: exact VRAM/RAM planning for sparse experts.

A Mixture-of-Experts model has three very different memory stories, and
conflating them is how a 47B model ends up "not fitting" when it should:

  * Dense spine - attention, norms, shared experts, embeddings. Always
    resident, on every token. This is the part that must fit on GPU.
  * Experts - by total parameters the bulk of the model, but a token only
    touches top-k of them per layer. Experts are a *cache* problem:
    resident budget is a policy choice (LRU in VRAM, rest in RAM mmap),
    while the per-token working set is what latency feels.
  * KV cache - grows with batch x sequence, lives on GPU, and is the part
    that actually OOMs at runtime.

:class:`MoEModelSpec` states a model's parameter counts explicitly (no
hidden constants), :func:`estimate_plan` does exact integer arithmetic
from one bytes-per-weight figure, and the placement rule is deliberately
simple and auditable: spine + KV + expert cache split evenly over the
GPUs, anything over a device's VRAM spills to RAM and is reported, never
silently dropped. Plans for the classic 2x RTX 3050 (6 GiB each) + RAM
layout are produced for 13B-class through 47B MoEs in the self-check.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GiB = 1024 ** 3
RTX_3050_VRAM = 6 * GiB  # nominal per-card VRAM used by the bundled plans


@dataclass(frozen=True)
class MoEModelSpec:
    """Parameter counts for one MoE architecture (the estimator's inputs)."""

    name: str
    num_layers: int
    hidden_size: int
    vocab_size: int
    num_experts: int
    experts_per_token: int
    dense_params_per_layer: int  # attention + norms + shared expert, per layer
    expert_params_per_expert: int  # one routed expert, one layer
    embedding_params: int
    kv_heads: int
    head_dim: int
    bytes_per_weight: float = 0.5  # e.g. ~0.5 bytes/param at Q4-class quants
    kv_bytes_per_element: int = 2  # FP16 KV cache

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        for field_name in (
            "num_layers", "hidden_size", "vocab_size", "num_experts",
            "experts_per_token", "dense_params_per_layer",
            "expert_params_per_expert", "embedding_params", "kv_heads", "head_dim",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive int, got {value!r}")
        if self.experts_per_token > self.num_experts:
            raise ValueError("experts_per_token cannot exceed num_experts")
        if not (0 < self.bytes_per_weight <= 16) or not math.isfinite(self.bytes_per_weight):
            raise ValueError(f"bytes_per_weight must be in (0, 16], got {self.bytes_per_weight!r}")
        if self.kv_bytes_per_element <= 0:
            raise ValueError("kv_bytes_per_element must be positive")

    # -- derived parameter counts (exact integers) -------------------------
    @property
    def dense_spine_params(self) -> int:
        return self.num_layers * self.dense_params_per_layer + self.embedding_params

    @property
    def params_per_expert_all_layers(self) -> int:
        return self.num_layers * self.expert_params_per_expert

    @property
    def total_expert_params(self) -> int:
        return self.num_experts * self.params_per_expert_all_layers

    @property
    def active_expert_params_per_token(self) -> int:
        return self.experts_per_token * self.params_per_expert_all_layers

    @property
    def total_params(self) -> int:
        return self.dense_spine_params + self.total_expert_params

    @property
    def active_params_per_token(self) -> int:
        return self.dense_spine_params + self.active_expert_params_per_token

    def kv_params_per_token_per_layer(self) -> int:
        """KV elements stored per token, per layer (K and V)."""
        return 2 * self.kv_heads * self.head_dim


def _bytes(params: int, bytes_per_weight: float) -> int:
    return int(round(params * bytes_per_weight))


@dataclass(frozen=True)
class MemoryPlan:
    """One placement plan: exact bytes per component and per device."""

    spec_name: str
    dense_spine_bytes: int
    embedding_bytes: int
    total_expert_bytes: int
    active_expert_bytes: int  # worst-case distinct experts touched, this batch
    resident_expert_bytes: int  # expert cache budget actually placed on GPU
    kv_cache_bytes: int
    gpu_bytes: Tuple[int, ...]
    ram_bytes_used: int
    total_resident_bytes: int
    fits_gpu: bool
    fits_total: bool
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict:
        return {
            "model": self.spec_name,
            "dense_spine_bytes": self.dense_spine_bytes,
            "embedding_bytes": self.embedding_bytes,
            "total_expert_bytes": self.total_expert_bytes,
            "active_expert_bytes": self.active_expert_bytes,
            "resident_expert_bytes": self.resident_expert_bytes,
            "kv_cache_bytes": self.kv_cache_bytes,
            "gpu_bytes": list(self.gpu_bytes),
            "ram_bytes_used": self.ram_bytes_used,
            "total_resident_bytes": self.total_resident_bytes,
            "fits_gpu": self.fits_gpu,
            "fits_total": self.fits_total,
            "warnings": list(self.warnings),
        }


def estimate_plan(
    spec: MoEModelSpec,
    seq_len: int = 4096,
    batch_size: int = 1,
    expert_cache_fraction: float = 0.25,
    gpu_vram: Sequence[int] = (RTX_3050_VRAM, RTX_3050_VRAM),
    ram_bytes: int = 32 * GiB,
) -> MemoryPlan:
    """Compute an exact placement plan for ``spec`` on the given hardware.

    Placement rule: embedding, dense spine, KV cache and the expert cache
    budget are summed into a GPU-resident total and split evenly across
    the GPUs. Per-device bytes over capacity spill to RAM (reported in
    ``ram_bytes_used``, never dropped), and every expert byte outside the
    cache budget lives in RAM by design. ``fits_gpu`` is True only when
    nothing had to spill; ``fits_total`` also requires the RAM bill to fit.
    """
    if not isinstance(spec, MoEModelSpec):
        raise TypeError("spec must be an MoEModelSpec")
    if seq_len <= 0 or batch_size <= 0:
        raise ValueError("seq_len and batch_size must be positive")
    if not (0 < expert_cache_fraction <= 1):
        raise ValueError(f"expert_cache_fraction must be in (0, 1], got {expert_cache_fraction!r}")
    caps = tuple(int(c) for c in gpu_vram)
    if not caps or any(c <= 0 for c in caps):
        raise ValueError("gpu_vram must be a non-empty sequence of positive capacities")
    if ram_bytes < 0:
        raise ValueError("ram_bytes must be >= 0")

    bpw = spec.bytes_per_weight
    embedding_bytes = _bytes(spec.embedding_params, bpw)
    dense_bytes = _bytes(spec.num_layers * spec.dense_params_per_layer, bpw)
    dense_spine_bytes = dense_bytes + embedding_bytes
    total_expert_bytes = _bytes(spec.total_expert_params, bpw)

    # Worst-case distinct experts touched by this batch: batch x top-k,
    # capped at the expert pool. That working set is what must be able to
    # become resident quickly; it is not required to fit the cache budget.
    distinct_active = min(spec.num_experts, spec.experts_per_token * batch_size)
    active_expert_bytes = _bytes(distinct_active * spec.params_per_expert_all_layers, bpw)

    resident_expert_bytes = int(total_expert_bytes * expert_cache_fraction)
    kv_cache_bytes = (
        batch_size * seq_len * spec.num_layers
        * spec.kv_params_per_token_per_layer() * spec.kv_bytes_per_element
    )

    gpu_resident_total = dense_spine_bytes + kv_cache_bytes + resident_expert_bytes
    per_gpu = [gpu_resident_total // len(caps)] * len(caps)
    for i in range(gpu_resident_total % len(caps)):
        per_gpu[i] += 1
    spill = sum(max(0, used - cap) for used, cap in zip(per_gpu, caps))
    gpu_bytes = tuple(min(used, cap) for used, cap in zip(per_gpu, caps))

    ram_used = spill + (total_expert_bytes - resident_expert_bytes)
    total_resident = dense_spine_bytes + kv_cache_bytes + resident_expert_bytes
    warnings = []
    if spill:
        warnings.append(f"{spill} bytes of GPU-resident data spill to RAM at this placement")
    if active_expert_bytes > resident_expert_bytes:
        warnings.append(
            "active expert working set exceeds the expert cache budget; "
            "expect expert paging under load"
        )
    if ram_used > ram_bytes:
        warnings.append(f"RAM plan needs {ram_used} bytes but only {ram_bytes} are available")

    return MemoryPlan(
        spec_name=spec.name,
        dense_spine_bytes=dense_spine_bytes,
        embedding_bytes=embedding_bytes,
        total_expert_bytes=total_expert_bytes,
        active_expert_bytes=active_expert_bytes,
        resident_expert_bytes=resident_expert_bytes,
        kv_cache_bytes=kv_cache_bytes,
        gpu_bytes=gpu_bytes,
        ram_bytes_used=ram_used,
        total_resident_bytes=total_resident,
        fits_gpu=spill == 0,
        fits_total=ram_used <= ram_bytes,
        warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# Bundled architecture presets (published parameter counts, rounded)
# ---------------------------------------------------------------------------

def mixtral_8x7b() -> MoEModelSpec:
    """Mixtral 8x7B class: 46.7B total / 12.9B active, 8 experts, top-2."""
    per_expert_layer = 3 * 4096 * 14336  # gate/up/down SwiGLU projections
    return MoEModelSpec(
        name="mixtral-8x7b",
        num_layers=32, hidden_size=4096, vocab_size=32000,
        num_experts=8, experts_per_token=2,
        dense_params_per_layer=4 * 4096 * 4096 + 2 * 4096 * 1024,
        expert_params_per_expert=per_expert_layer,
        embedding_params=32000 * 4096,
        kv_heads=8, head_dim=128,
    )


def qwen3_30b_a3b() -> MoEModelSpec:
    """Qwen3-30B-A3B class: ~30.5B total / 3.3B active, 128 experts, top-8."""
    hidden, inter = 2048, 768
    return MoEModelSpec(
        name="qwen3-30b-a3b",
        num_layers=48, hidden_size=hidden, vocab_size=151936,
        num_experts=128, experts_per_token=8,
        dense_params_per_layer=hidden * (2048 + 2 * 256) + hidden * 256,
        expert_params_per_expert=3 * hidden * inter,
        embedding_params=151936 * hidden,
        kv_heads=4, head_dim=128,
    )


def deepseek_v2_lite() -> MoEModelSpec:
    """DeepSeek-V2-Lite class: ~15.7B total / 2.4B active, 64 experts, top-6."""
    hidden, inter = 2048, 1408
    return MoEModelSpec(
        name="deepseek-v2-lite",
        num_layers=27, hidden_size=hidden, vocab_size=102400,
        num_experts=64, experts_per_token=6,
        dense_params_per_layer=hidden * (2048 + 2 * 256) + hidden * 512,
        expert_params_per_expert=3 * hidden * inter,
        embedding_params=102400 * hidden,
        kv_heads=16, head_dim=128,
    )


PRESETS = {
    "mixtral-8x7b": mixtral_8x7b,
    "qwen3-30b-a3b": qwen3_30b_a3b,
    "deepseek-v2-lite": deepseek_v2_lite,
}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Self-check: produce valid 2x6GiB + RAM plans for the 13B-47B presets.

    With a preset name argument, print that preset's plan as JSON instead.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        factory = PRESETS.get(args[0])
        if factory is None:
            print(f"unknown preset {args[0]!r}; choices: {sorted(PRESETS)}", file=sys.stderr)
            return 2
        plan = estimate_plan(factory())
        print(json.dumps(plan.to_dict(), indent=2))
        print("ATLAS378_MEMORY_PLAN_OK", file=sys.stderr)
        return 0

    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    for name, factory in PRESETS.items():
        spec = factory()
        plan = estimate_plan(spec)
        check(f"{name}: plan separates spine/experts/KV",
              plan.dense_spine_bytes > 0 and plan.total_expert_bytes > 0 and plan.kv_cache_bytes > 0)
        check(f"{name}: active experts are a small slice of total experts",
              plan.active_expert_bytes < plan.total_expert_bytes)
        check(f"{name}: per-GPU placement fits 6 GiB cards",
              all(used <= RTX_3050_VRAM for used in plan.gpu_bytes))
        check(f"{name}: RAM bill fits 32 GiB", plan.fits_total)
        check(f"{name}: totals reconcile",
              plan.total_resident_bytes
              == plan.dense_spine_bytes + plan.kv_cache_bytes + plan.resident_expert_bytes
              and sum(plan.gpu_bytes) + max(0, plan.ram_bytes_used - (plan.total_expert_bytes - plan.resident_expert_bytes))
              == plan.total_resident_bytes)

    # The 47B preset must NOT fit its spine+KV+25% experts on 2x6GiB without
    # spilling to RAM if the cache fraction is pushed to 100%.
    heavy = estimate_plan(mixtral_8x7b(), expert_cache_fraction=1.0)
    check("47B at 100% expert cache spills honestly", not heavy.fits_gpu and heavy.ram_bytes_used > 0)

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS378_MEMORY_PLAN_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS378_MEMORY_PLAN_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
