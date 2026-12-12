"""ATLAS-207: greedy / LPT dual-GPU + CPU layer placement planner.

Assigns transformer layers across devices (``cuda:0``, ``cuda:1``,
``cpu``) while respecting per-device VRAM/RAM caps:

* ``greedy`` - sequential fill in device preference order: contiguous
  layer ranges spill from the first device to the next only when the
  next layer does not fit. Minimizes device switches (transfers).
* ``lpt`` - longest-processing-time scheduling: layers are considered
  largest-first and each goes to the currently least-loaded device
  that can still fit it, balancing bytes across devices (at the cost
  of more transfers). Per-device layer lists are re-sorted into
  execution order.

The embedding is pinned to the first device and the LM head to the
last device that hosts a layer (or the first device when there are no
layers); pinned bytes count against those devices' caps. Every plan
is validated before returning: all layers assigned exactly once,
every device within cap. Pure arithmetic - no torch/CUDA imports.
Layer byte costs can be derived from a `vram_planner.ModelShape` via
[`layers_from_shape`], or supplied directly as [`LayerCost`] rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


class PlacementError(ValueError):
    """Invalid devices/layers, unknown strategy, or a layer that fits nowhere."""


@dataclass(frozen=True)
class LayerCost:
    """Bytes one layer needs on whichever device hosts it."""

    layer: int
    weights_bytes: int
    kv_bytes: int = 0

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise PlacementError(f"layer index must be >= 0, got {self.layer}")
        if self.weights_bytes < 0 or self.kv_bytes < 0:
            raise PlacementError(
                f"layer {self.layer} has negative bytes (weights={self.weights_bytes}, kv={self.kv_bytes})")

    @property
    def total_bytes(self) -> int:
        return self.weights_bytes + self.kv_bytes


@dataclass(frozen=True)
class Device:
    """One placement target with a hard byte cap."""

    name: str
    capacity_bytes: int
    reserve_bytes: int = 0

    def __post_init__(self) -> None:
        if not self.name:
            raise PlacementError("device name must be non-empty")
        if self.capacity_bytes < 0 or self.reserve_bytes < 0:
            raise PlacementError(f"device {self.name!r} has negative capacity/reserve")
        if self.reserve_bytes > self.capacity_bytes:
            raise PlacementError(
                f"device {self.name!r} reserve {self.reserve_bytes} exceeds capacity {self.capacity_bytes}")

    @property
    def usable_bytes(self) -> int:
        return self.capacity_bytes - self.reserve_bytes

    @property
    def is_cpu(self) -> bool:
        return self.name == "cpu"


@dataclass
class PlacementPlan:
    """Assignment result: layers per device (execution order), usage."""

    assignments: dict[str, list[int]]
    used_bytes: dict[str, int]
    devices: dict[str, Device]
    strategy: str
    embed_bytes: int = 0
    head_bytes: int = 0
    embed_device: str | None = None
    head_device: str | None = None

    def layers_on(self, device: str) -> list[int]:
        return list(self.assignments.get(device, []))

    def transfers(self) -> int:
        """Device switches along the layer sequence 0..N-1."""
        seq: dict[int, str] = {}
        for dev, layers in self.assignments.items():
            for layer in layers:
                seq[layer] = dev
        if not seq:
            return 0
        ordered = [seq[i] for i in sorted(seq)]
        return sum(1 for a, b in zip(ordered, ordered[1:]) if a != b)

    def valid(self) -> bool:
        seen: list[int] = []
        for dev, layers in self.assignments.items():
            device = self.devices[dev]
            if self.used_bytes[dev] > device.usable_bytes:
                return False
            seen.extend(layers)
        return sorted(seen) == list(range(len(seen)))

    def max_used_bytes(self) -> int:
        return max(self.used_bytes.values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "assignments": {d: list(ls) for d, ls in self.assignments.items()},
            "used_bytes": dict(self.used_bytes),
            "remaining_bytes": {d: self.devices[d].usable_bytes - self.used_bytes[d]
                                for d in self.assignments},
            "transfers": self.transfers(),
            "embed": {"device": self.embed_device, "bytes": self.embed_bytes},
            "head": {"device": self.head_device, "bytes": self.head_bytes},
            "valid": self.valid(),
        }


def _validate_devices(devices: Sequence[Device]) -> list[Device]:
    if not devices:
        raise PlacementError("at least one device is required")
    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise PlacementError(f"duplicate device names: {dupes}")
    # Preference order: cuda:0, cuda:1, other cuda:N, then cpu last-ish
    # as given - callers order the list; we keep their order.
    return list(devices)


def _validate_layers(layers: Sequence[LayerCost]) -> list[LayerCost]:
    ordered = sorted(layers, key=lambda c: c.layer)
    ids = [c.layer for c in ordered]
    if ids != list(range(len(ids))):
        raise PlacementError(
            f"layer indices must be exactly 0..{len(ids) - 1} with no gaps/duplicates, got {ids}")
    return ordered


def plan_placement(
    layers: Sequence[LayerCost],
    devices: Sequence[Device],
    *,
    strategy: str = "greedy",
    embed_bytes: int = 0,
    head_bytes: int = 0,
) -> PlacementPlan:
    """Assign every layer to a device respecting usable caps.

    Raises PlacementError for duplicate/empty devices, malformed layer
    indices, unknown strategy, pinned embed/head that do not fit, or
    any layer that fits on no device.
    """
    strategy = (strategy or "greedy").strip().lower()
    if strategy not in ("greedy", "lpt"):
        raise PlacementError(f"unknown placement strategy {strategy!r} (want 'greedy' or 'lpt')")
    if embed_bytes < 0 or head_bytes < 0:
        raise PlacementError("embed_bytes/head_bytes must be >= 0")
    devs = _validate_devices(list(devices))
    ordered = _validate_layers(list(layers))

    used: dict[str, int] = {d.name: 0 for d in devs}
    assignments: dict[str, list[int]] = {d.name: [] for d in devs}

    def remaining(dev: Device) -> int:
        return dev.usable_bytes - used[dev.name]

    # Pin embedding to the first device; LM head goes to the LAST device
    # that ends up hosting layers (resolved after layer assignment, but
    # capacity is reserved now on the last device in preference order
    # among devices that could host layers - we instead place the head
    # after layers and re-check; simpler: reserve on final layer device
    # below by trying devices from last to first).
    embed_device = devs[0].name
    if embed_bytes > remaining(devs[0]):
        raise PlacementError(
            f"embedding ({embed_bytes} bytes) does not fit on first device {embed_device!r} "
            f"({remaining(devs[0])} usable)")
    used[embed_device] += embed_bytes

    if strategy == "greedy":
        current = 0
        for cost in ordered:
            # Advance while the current device cannot fit this layer.
            while current < len(devs) and cost.total_bytes > remaining(devs[current]):
                current += 1
            if current >= len(devs):
                raise PlacementError(
                    f"layer {cost.layer} ({cost.total_bytes} bytes) fits on no device "
                    f"(remaining: { {d.name: remaining(d) for d in devs} })")
            dev = devs[current]
            assignments[dev.name].append(cost.layer)
            used[dev.name] += cost.total_bytes
    else:  # lpt: largest layer first onto the least-loaded fitting device
        for cost in sorted(ordered, key=lambda c: (-c.total_bytes, c.layer)):
            candidates = [d for d in devs if cost.total_bytes <= remaining(d)]
            if not candidates:
                raise PlacementError(
                    f"layer {cost.layer} ({cost.total_bytes} bytes) fits on no device "
                    f"(remaining: { {d.name: remaining(d) for d in devs} })")
            chosen = min(candidates, key=lambda d: (used[d.name], devs.index(d)))
            assignments[chosen.name].append(cost.layer)
            used[chosen.name] += cost.total_bytes
        for layers_on in assignments.values():
            layers_on.sort()

    # LM head: last device (in preference order) hosting at least one
    # layer; fall back to the embed device for a layer-less model.
    hosting = [d for d in devs if assignments[d.name]]
    head_device = hosting[-1].name if hosting else embed_device
    if head_bytes > remaining(devs[[d.name for d in devs].index(head_device)]):
        raise PlacementError(
            f"LM head ({head_bytes} bytes) does not fit on last hosting device {head_device!r} "
            f"({remaining(devs[[d.name for d in devs].index(head_device)])} remaining)")
    used[head_device] += head_bytes

    plan = PlacementPlan(
        assignments=assignments, used_bytes=used,
        devices={d.name: d for d in devs}, strategy=strategy,
        embed_bytes=embed_bytes, head_bytes=head_bytes,
        embed_device=embed_device, head_device=head_device,
    )
    if not plan.valid():  # defensive: internal consistency before returning
        raise PlacementError(f"internal error: produced invalid plan {plan.to_dict()}")
    return plan


def layers_from_shape(shape, dtype: str = "F16", *, ctx_len: int = 2048,
                      kv_dtype: str = "F16", batch: int = 1) -> tuple[list[LayerCost], int, int]:
    """(per-layer costs, embed_bytes, head_bytes) from a vram_planner shape."""
    from atlas.memory.vram_planner import kv_bytes_per_layer, weight_bytes  # noqa: PLC0415

    costs = [
        LayerCost(layer=i,
                  weights_bytes=weight_bytes(shape.layer_params(), dtype),
                  kv_bytes=kv_bytes_per_layer(shape, ctx_len, kv_dtype, batch))
        for i in range(shape.num_layers)
    ]
    embed = weight_bytes(shape.embed_params(), dtype)
    head = 0 if shape.tie_embeddings else weight_bytes(shape.head_params(), dtype)
    return costs, embed, head


__all__ = [
    "Device",
    "LayerCost",
    "PlacementError",
    "PlacementPlan",
    "layers_from_shape",
    "plan_placement",
]
