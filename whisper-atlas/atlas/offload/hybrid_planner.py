"""ATLAS-403: hybrid 2xGPU + CPU offload planner for 6GB-class GPUs.

Computes the optimal contiguous layer split across ``cuda:0``,
``cuda:1`` and CPU RAM. Layers execute sequentially, so a hybrid plan
is two cut points: ``[0,a)`` on the first device, ``[a,b)`` on the
second, ``[b,N)`` on CPU. Every feasible split is scored and the best
wins - primary objective is maximizing layers resident on the GPUs
(minimizing the CPU segment, the slow path), secondary is balancing
GPU utilization, then fewer transfers and lexicographic cut points
for determinism.

Headroom is reserved explicitly, never discovered by OOM at runtime:

* per-GPU ``reserve_bytes`` (driver/context overhead), plus a flat
  ``scratch_bytes`` per GPU (workspace activations), plus optional
  ``safety_margin_fraction`` of each GPU's total;
* KV-cache bytes are part of each layer's cost (see
  `atlas.memory.placement.layers_from_shape` with a context length),
  so KV growth is already inside the caps;
* the embedding is pinned to the first device and the LM head to the
  last device hosting a layer, exactly as in `placement.py`.

Plans validate through `atlas.memory.placement.PlacementPlan.valid`;
an infeasible model (bigger than every device combined) raises
`HybridPlacementError` naming the totals instead of producing a
plan that would OOM at load time.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from atlas.memory.placement import Device, LayerCost, PlacementPlan, plan_placement

MB = 1024 * 1024


class HybridPlacementError(ValueError):
    """No feasible hybrid split, or invalid planner inputs."""


@dataclass(frozen=True)
class GpuBudget:
    """One GPU's byte budget (e.g. a 6 GiB RTX 3050)."""

    name: str
    total_bytes: int
    reserve_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise HybridPlacementError("GPU name must be non-empty")
        if self.total_bytes < 0 or self.reserve_bytes < 0:
            raise HybridPlacementError(f"GPU {self.name!r} has negative total/reserve")
        if self.reserve_bytes > self.total_bytes:
            raise HybridPlacementError(
                f"GPU {self.name!r} reserve {self.reserve_bytes} exceeds total {self.total_bytes}")

    @property
    def usable_bytes(self) -> int:
        """Bytes available for weights+KV before scratch/margin."""
        return self.total_bytes - self.reserve_bytes


@dataclass
class HybridPlan:
    """Optimal split result wrapping the validated placement plan."""

    placement: PlacementPlan
    splits: tuple[int, int]  # (layers on device0, layers on device0+device1)
    device_names: tuple[str, ...]
    utilizations: dict[str, float]
    scratch_reserved_bytes: int

    @property
    def assignments(self) -> dict[str, list[int]]:
        return self.placement.assignments

    def layers_on(self, device: str) -> list[int]:
        return self.placement.layers_on(device)

    def transfers(self) -> int:
        return self.placement.transfers()

    def valid(self) -> bool:
        return self.placement.valid()

    def to_dict(self) -> dict[str, Any]:
        d = self.placement.to_dict()
        d["hybrid"] = {
            "splits": list(self.splits),
            "device_names": list(self.device_names),
            "utilizations": dict(self.utilizations),
            "scratch_reserved_bytes_per_gpu": self.scratch_reserved_bytes,
        }
        return d


def _optimal_split(
    costs: list[LayerCost],
    segments: list[tuple[str, int]],  # (device_name, usable_bytes) in order
    embed_bytes: int,
    head_bytes: int,
) -> tuple[tuple[int, ...], dict[str, int]]:
    """Brute-force every contiguous split; return (cuts, used_bytes).

    With at most 3 segments the cut space is O(N1 * N2) and layer
    counts are at most a few hundred, so exhaustive search is cheap
    and exact (no heuristic drift).
    """
    n = len(costs)
    prefix = [0]
    for c in costs:
        prefix.append(prefix[-1] + c.total_bytes)

    def seg_bytes(lo: int, hi: int) -> int:
        return prefix[hi] - prefix[lo]

    nseg = len(segments)
    best = None  # (score_tuple, cuts, used)

    def consider(cuts: tuple[int, ...]) -> None:
        nonlocal best
        bounds = (0,) + cuts + (n,)
        used: dict[str, int] = {}
        transfers = 0
        prev_nonempty = False
        for si, (dev_name, usable) in enumerate(segments):
            lo, hi = bounds[si], bounds[si + 1]
            amount = seg_bytes(lo, hi)
            if si == 0:
                amount += embed_bytes
            if hi > lo:
                if prev_nonempty:
                    transfers += 1
                prev_nonempty = True
            used[dev_name] = amount
            if amount > usable:
                return  # infeasible
        # LM head lands on the last device hosting a layer.
        head_dev = None
        for si in range(nseg - 1, -1, -1):
            if bounds[si + 1] > bounds[si]:
                head_dev = segments[si][0]
                break
        if head_dev is None:
            head_dev = segments[0][0]
        used[head_dev] += head_bytes
        if used[head_dev] > dict(segments)[head_dev]:
            return
        # Objective: (1) maximize layers resident on GPUs (minimize the
        # CPU segment - CPU execution is the slow path), (2) balance
        # utilization across GPUs, (3) fewer transfers, (4) lexicographic
        # cuts for determinism. CPU utilization deliberately does not
        # enter the balance term: RAM is the spillover, not a peer.
        cpu_layers = bounds[-1] - bounds[-2] if segments[-1][0] == "cpu" else 0
        gpu_utils = [used[name] / usable if usable else 0.0
                     for name, usable in segments if name != "cpu"]
        score = (cpu_layers, max(gpu_utils) if gpu_utils else 0.0, transfers, cuts)
        if best is None or score < best[0]:
            best = (score, cuts, used)

    if nseg == 1:
        consider(())
    elif nseg == 2:
        for a in range(n + 1):
            consider((a,))
    else:  # 3 segments: cuda:0, cuda:1, cpu
        for a in range(n + 1):
            for b in range(a, n + 1):
                consider((a, b))
    if best is None:
        return (), {}
    return best[1], best[2]


def plan_hybrid_offload(
    layers: Sequence[LayerCost],
    *,
    gpus: Sequence[GpuBudget] = (),
    cpu_ram_bytes: int,
    scratch_reserve_bytes: int = 256 * MB,
    safety_margin_fraction: float = 0.0,
    embed_bytes: int = 0,
    head_bytes: int = 0,
) -> HybridPlan:
    """Optimal contiguous split across up to 2 GPUs + CPU.

    ``gpus`` holds 0, 1 or 2 budgets (``cuda:0`` / ``cuda:1``); CPU RAM
    is always the final segment. Each GPU's usable bytes are
    ``total - reserve - scratch - safety_margin``; KV bytes are part
    of each layer cost. Raises HybridPlacementError when no split fits.
    """
    if cpu_ram_bytes < 0:
        raise HybridPlacementError("cpu_ram_bytes must be >= 0")
    if scratch_reserve_bytes < 0:
        raise HybridPlacementError("scratch_reserve_bytes must be >= 0")
    if not (0.0 <= safety_margin_fraction < 1.0):
        raise HybridPlacementError(
            f"safety_margin_fraction must be in [0, 1), got {safety_margin_fraction}")
    if len(gpus) > 2:
        raise HybridPlacementError(f"at most 2 GPUs are supported, got {len(gpus)}")
    names = [g.name for g in gpus]
    if len(set(names)) != len(names):
        raise HybridPlacementError(f"duplicate GPU names: {names}")
    if embed_bytes < 0 or head_bytes < 0:
        raise HybridPlacementError("embed_bytes/head_bytes must be >= 0")

    segments: list[tuple[str, int]] = []
    for gpu in gpus:
        margin = int(gpu.total_bytes * safety_margin_fraction)
        usable = gpu.total_bytes - gpu.reserve_bytes - scratch_reserve_bytes - margin
        if usable > 0:
            segments.append((gpu.name, usable))
    segments.append(("cpu", cpu_ram_bytes))
    if segments == [("cpu", cpu_ram_bytes)] and cpu_ram_bytes == 0 and layers:
        raise HybridPlacementError("no usable device capacity (0-byte CPU RAM and no usable GPU)")

    ordered = sorted(layers, key=lambda c: c.layer)
    ids = [c.layer for c in ordered]
    if ids != list(range(len(ids))):
        raise HybridPlacementError(f"layer indices must be 0..{len(ids) - 1}, got {ids}")

    cuts, used = _optimal_split(ordered, segments, embed_bytes, head_bytes)
    if not used:
        total_need = sum(c.total_bytes for c in ordered) + embed_bytes + head_bytes
        total_cap = sum(u for _, u in segments)
        raise HybridPlacementError(
            f"no feasible split: model needs {total_need} bytes but devices offer "
            f"{total_cap} usable bytes across {[n for n, _ in segments]} "
            f"(scratch reserve {scratch_reserve_bytes}/GPU applied)")

    # Materialize the validated PlacementPlan from the chosen cuts.
    bounds = (0,) + cuts + (len(ordered),)
    assignments: dict[str, list[int]] = {}
    for si, (dev_name, _usable) in enumerate(segments):
        assignments[dev_name] = list(range(bounds[si], bounds[si + 1]))
    devices = {name: Device(name, usable) for name, usable in segments}
    placement = PlacementPlan(
        assignments=assignments,
        used_bytes=dict(used),
        devices=devices,
        strategy="optimal-hybrid",
        embed_bytes=embed_bytes,
        head_bytes=head_bytes,
        embed_device=segments[0][0],
        head_device=next(
            (segments[si][0] for si in range(len(segments) - 1, -1, -1)
             if bounds[si + 1] > bounds[si]),
            segments[0][0],
        ),
    )
    if not placement.valid():
        raise HybridPlacementError(f"internal error: invalid hybrid plan {placement.to_dict()}")
    utilizations = {
        name: (used[name] / usable if usable else 0.0) for name, usable in segments
    }
    # splits reported as cumulative layer counts per boundary
    splits = cuts if len(cuts) == 2 else (cuts[0], cuts[0]) if cuts else (0, 0)
    if len(segments) == 2:
        splits = (cuts[0], len(ordered)) if cuts else (0, 0)
    elif len(segments) == 1:
        splits = (len(ordered), len(ordered))
    return HybridPlan(
        placement=placement,
        splits=splits,
        device_names=tuple(name for name, _ in segments),
        utilizations=utilizations,
        scratch_reserved_bytes=scratch_reserve_bytes,
    )


def plan_for_model(
    shape,
    dtype: str = "F16",
    *,
    ctx_len: int = 2048,
    kv_dtype: str = "F16",
    batch: int = 1,
    gpu_totals_bytes: Sequence[int] = (6 * 1024 * 1024 * 1024,) * 2,
    gpu_reserve_bytes: int = 256 * MB,
    cpu_ram_bytes: int = 32 * 1024 * 1024 * 1024,
    scratch_reserve_bytes: int = 256 * MB,
    safety_margin_fraction: float = 0.0,
) -> HybridPlan:
    """Plan a real model shape (vram_planner.ModelShape) onto 2x6GB + CPU."""
    from atlas.memory.placement import layers_from_shape  # noqa: PLC0415

    costs, embed_b, head_b = layers_from_shape(
        shape, dtype, ctx_len=ctx_len, kv_dtype=kv_dtype, batch=batch)
    gpus = [
        GpuBudget(name=f"cuda:{i}", total_bytes=int(total),
                  reserve_bytes=int(gpu_reserve_bytes))
        for i, total in enumerate(gpu_totals_bytes)
    ]
    return plan_hybrid_offload(
        costs, gpus=gpus, cpu_ram_bytes=int(cpu_ram_bytes),
        scratch_reserve_bytes=int(scratch_reserve_bytes),
        safety_margin_fraction=safety_margin_fraction,
        embed_bytes=embed_b, head_bytes=head_b,
    )


__all__ = [
    "GpuBudget",
    "HybridPlacementError",
    "HybridPlan",
    "plan_for_model",
    "plan_hybrid_offload",
]
