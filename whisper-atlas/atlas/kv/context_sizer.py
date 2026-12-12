"""Conservative paged KV sizing against each device's live free-memory budget.

Free bytes must be measured AFTER resident weights are loaded. Reserve covers
attention workspaces, allocator fragmentation and other concurrent allocations.
This sizes KV storage, not an assurance that arbitrary future GPU work will fit.
FP8 uses one float32 scale per head vector; Q8_0 uses GGML 34-byte/32-value
blocks, padded independently for every K/V head. INT8 uses float32 block scales.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.errors import OutOfMemoryError
from atlas.memory.vram_planner import (
    ModelShape, PlannerInputError, kv_bytes_per_layer,
)

GIB = 1024 ** 3
DEFAULT_RESERVE = 512 * 1024 ** 2


def _integer(name: str, value: int, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise PlannerInputError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True)
class KVDeviceBudget:
    name: str
    free_bytes: int
    num_layers: int
    reserve_bytes: int = DEFAULT_RESERVE

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise PlannerInputError("device name must be a nonempty string")
        _integer("free_bytes", self.free_bytes, 0)
        _integer("num_layers", self.num_layers, 0)
        _integer("reserve_bytes", self.reserve_bytes, 0)

    @property
    def usable_bytes(self) -> int:
        return max(0, self.free_bytes - self.reserve_bytes)


@dataclass(frozen=True)
class ContextSize:
    max_context_len: int
    kv_dtype: str
    batch_size: int
    page_tokens: int
    allocated_tokens: int
    limiting_devices: tuple[str, ...]
    kv_bytes_by_device: dict[str, int]
    usable_bytes_by_device: dict[str, int]
    capacity_by_device: dict[str, int]

    def to_dict(self) -> dict:
        return asdict(self)


def kv_bytes_per_token(shape: ModelShape, kv_dtype: str = "F16",
                       batch_size: int = 1) -> int:
    _integer("batch_size", batch_size)
    for name in ("num_layers", "hidden_size", "num_heads", "num_kv_heads"):
        _integer(name, getattr(shape, name))
    if not isinstance(kv_dtype, str):
        raise PlannerInputError("kv_dtype must be a string")
    dtype = kv_dtype.upper()
    if dtype in ("F32", "F16", "BF16", "I8"):
        return kv_bytes_per_layer(shape, 1, dtype, batch_size)
    blocks = (shape.head_dim + 31) // 32
    if dtype == "Q8_0":
        head_bytes = blocks * 34
    elif dtype == "INT8":
        head_bytes = blocks * 36
    elif dtype == "FP8":
        head_bytes = shape.head_dim + 4
    else:
        raise PlannerInputError(f"unsupported KV dtype {kv_dtype!r}")
    return 2 * batch_size * shape.num_kv_heads * head_bytes


def compute_safe_context(
    shape: ModelShape,
    devices: Sequence[KVDeviceBudget],
    *,
    kv_dtype: str = "F16",
    batch_size: int = 1,
    page_tokens: int = 16,
    page_overhead_bytes: int = 0,
    max_context_len: int | None = None,
) -> ContextSize:
    """Bound context by the weakest placed device, never pooled VRAM.

    num_layers is the actual placement on each device, including any CPU
    layers (use free RAM for that device). All model layers must be accounted
    for exactly once. page_overhead_bytes covers per-device, per-page metadata
    across the batch; packed data and scale overhead are always accounted for.
    """
    _integer("page_tokens", page_tokens)
    _integer("page_overhead_bytes", page_overhead_bytes, 0)
    if max_context_len is not None:
        _integer("max_context_len", max_context_len)
    per_layer = kv_bytes_per_token(shape, kv_dtype, batch_size)
    if not devices or not all(isinstance(device, KVDeviceBudget) for device in devices):
        raise PlannerInputError("devices must contain KVDeviceBudget entries")
    names = [device.name for device in devices]
    if len(names) != len(set(names)):
        raise PlannerInputError("device names must be unique")
    if sum(device.num_layers for device in devices) != shape.num_layers:
        raise PlannerInputError("device layer counts must sum to model num_layers")
    page_bytes = {
        device.name: (device.num_layers * per_layer * page_tokens +
                      page_overhead_bytes if device.num_layers else 0)
        for device in devices
    }
    capacities = {
        device.name: device.usable_bytes // page_bytes[device.name] * page_tokens
        for device in devices if device.num_layers
    }
    capacity = min(capacities.values())
    if capacity == 0:
        failed = ", ".join(name for name, tokens in capacities.items() if tokens == 0)
        raise OutOfMemoryError(cause=f"no complete KV page fits on {failed}")
    context = min(capacity, max_context_len) if max_context_len is not None else capacity
    pages = (context + page_tokens - 1) // page_tokens
    return ContextSize(
        max_context_len=context, kv_dtype=kv_dtype.upper(), batch_size=batch_size,
        page_tokens=page_tokens, allocated_tokens=pages * page_tokens,
        limiting_devices=tuple(name for name, tokens in capacities.items()
                               if tokens == capacity),
        kv_bytes_by_device={name: pages * size for name, size in page_bytes.items()},
        usable_bytes_by_device={device.name: device.usable_bytes for device in devices},
        capacity_by_device=capacities,
    )


def main() -> int:
    from atlas.memory.vram_planner import LLAMA3_8B

    for gib in (6, 12):
        devices = [KVDeviceBudget("cuda:0", gib * GIB, 20),
                   KVDeviceBudget("cuda:1", 6 * GIB, 12)]
        for dtype in ("F32", "F16", "BF16", "FP8", "Q8_0", "INT8"):
            result = compute_safe_context(LLAMA3_8B, devices, kv_dtype=dtype,
                                          batch_size=2)
            for name, required in result.kv_bytes_by_device.items():
                if required > result.usable_bytes_by_device[name]:
                    raise AssertionError(f"KV budget exceeded on {name}")
            print(json.dumps({"gpu0_gib": gib, **result.to_dict()}, sort_keys=True))
    print("ATLAS_416_OK: 6GB/12GB per-device KV budgets respected")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
