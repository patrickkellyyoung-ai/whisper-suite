"""Multi-GPU split coordinator for ATLAS native inference (ATLAS3-072).

Two split strategies, both sized by each device's usable memory:

* Pipeline split  - contiguous layer ranges per device (``plan_pipeline``).
  Layer counts are proportional to usable VRAM, using largest-remainder
  rounding so the counts always sum to the layer total and every device gets
  at least one layer when there are enough layers.
* Tensor split   - column ranges of one weight matrix per device
  (``plan_tensor``), each range a multiple of the block width so quantised
  blocks are never cut.

``tensor_matmul`` runs a column-split matrix product across real CUDA devices
and gathers the partial results on the first device. It is the numerical check
that the split is lossless.

Only CUDA devices are executed here. A Vulkan or wgpu device can be described
in the same ``Device`` form and planned, but the executor is CUDA-only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

BLOCK_WIDTH = 32


class SplitError(ValueError):
    """Raised for an impossible or inconsistent split request."""


@dataclass(frozen=True)
class Device:
    name: str
    kind: str          # "cuda" | "vulkan"
    index: int
    vram_bytes: int
    reserve_fraction: float = 0.10   # headroom kept free on each device

    @property
    def usable_bytes(self) -> int:
        return int(self.vram_bytes * (1.0 - self.reserve_fraction))


@dataclass(frozen=True)
class LayerRange:
    device: Device
    start: int          # inclusive
    stop: int           # exclusive

    @property
    def count(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class ColumnRange:
    device: Device
    start: int
    stop: int


def _largest_remainder(total: int, weights: Sequence[int]) -> list[int]:
    if total < 0:
        raise SplitError("total must be non-negative")
    s = sum(weights)
    if s <= 0:
        raise SplitError("no device has usable memory")
    raw = [total * w / s for w in weights]
    base = [int(x) for x in raw]
    left = total - sum(base)
    order = sorted(range(len(weights)), key=lambda i: (raw[i] - base[i], -i), reverse=True)
    for i in order[:left]:
        base[i] += 1
    return base


def plan_pipeline(n_layers: int, devices: Sequence[Device]) -> list[LayerRange]:
    """Assign contiguous layer ranges proportional to usable VRAM."""
    if n_layers < 1:
        raise SplitError("n_layers must be positive")
    if not devices:
        raise SplitError("at least one device is required")
    if len({d.name + str(d.index) for d in devices}) != len(devices):
        raise SplitError("devices must be distinct")
    weights = [d.usable_bytes for d in devices]
    counts = _largest_remainder(n_layers, weights)
    if len(devices) <= n_layers:
        # Guarantee at least one layer per device by moving layers from the largest.
        for i in range(len(counts)):
            while counts[i] == 0:
                donor = max(range(len(counts)), key=lambda j: counts[j])
                if counts[donor] <= 1:
                    break
                counts[donor] -= 1
                counts[i] += 1
    out = []
    cursor = 0
    for dev, c in zip(devices, counts):
        out.append(LayerRange(dev, cursor, cursor + c))
        cursor += c
    assert cursor == n_layers
    return out


def plan_tensor(n_cols: int, devices: Sequence[Device]) -> list[ColumnRange]:
    """Split ``n_cols`` columns across devices in block-aligned ranges."""
    if n_cols < BLOCK_WIDTH or n_cols % BLOCK_WIDTH:
        raise SplitError(f"n_cols must be a positive multiple of {BLOCK_WIDTH}")
    if not devices:
        raise SplitError("at least one device is required")
    n_blocks = n_cols // BLOCK_WIDTH
    if len(devices) > n_blocks:
        raise SplitError("more devices than column blocks")
    weights = [d.usable_bytes for d in devices]
    counts = _largest_remainder(n_blocks, weights)
    for i in range(len(counts)):
        while counts[i] == 0:
            donor = max(range(len(counts)), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] += 1
    out = []
    cursor = 0
    for dev, c in zip(devices, counts):
        width = c * BLOCK_WIDTH
        out.append(ColumnRange(dev, cursor, cursor + width))
        cursor += width
    assert cursor == n_cols
    return out


def describe(plan: Sequence[LayerRange]) -> list[dict]:
    return [{"device": r.device.name, "layers": [r.start, r.stop], "count": r.count} for r in plan]


def discover_cuda_devices() -> list[Device]:
    """Describe the visible CUDA devices using torch."""
    import torch  # noqa: PLC0415

    out = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        out.append(Device(name=props.name, kind="cuda", index=i,
                          vram_bytes=int(props.total_memory)))
    return out


def tensor_matmul(x_cpu, w_cpu, plan: Sequence[ColumnRange]):
    """Compute ``x @ w`` by splitting w's columns across CUDA devices.

    Returns the gathered float32 result on the first device of the plan.
    """
    import torch  # noqa: PLC0415

    if any(p.device.kind != "cuda" for p in plan):
        raise SplitError("tensor_matmul executes on CUDA devices only")
    if w_cpu.shape[1] != plan[-1].stop:
        raise SplitError("plan does not cover all columns of w")
    if w_cpu.shape[1] != sum(p.stop - p.start for p in plan):
        raise SplitError("plan ranges are not contiguous")
    parts = []
    for p in plan:
        dev = f"cuda:{p.device.index}"
        xi = x_cpu.to(dev)
        wi = w_cpu[:, p.start:p.stop].to(dev)
        parts.append(xi @ wi)
    head = f"cuda:{plan[0].device.index}"
    gathered = [parts[0]] + [t.to(head) for t in parts[1:]]
    torch.cuda.synchronize()
    return torch.cat(gathered, dim=1)
