"""Measure registered layer storage and enforce live/soft CUDA load ceilings."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class DeviceCeiling:
    device: str
    max_bytes: int
    reserve_bytes: int = 64 * 1024 ** 2

    def __post_init__(self) -> None:
        for name in ("max_bytes", "reserve_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        match = re.fullmatch(r"cuda:(0|[1-9][0-9]*)", self.device) if isinstance(self.device, str) else None
        if match is None or int(match.group(1)) >= torch.cuda.device_count():
            raise ValueError(f"invalid or unavailable CUDA device: {self.device}")


@dataclass(frozen=True)
class LayerMeasurement:
    layer: int
    device: str
    storage_bytes: int
    allocated_bytes: int
    reason: str


@dataclass
class RebalanceResult:
    layers: tuple[nn.Module, ...]
    measurements: tuple[LayerMeasurement, ...]
    used_bytes: dict[str, int]

    def to_dict(self) -> dict:
        return {"layers": [asdict(item) for item in self.measurements],
                "used_bytes": dict(self.used_bytes)}


def _storages(module: nn.Module) -> dict[tuple[str, int], int]:
    storages = {}
    for tensor in (*module.parameters(), *module.buffers()):
        if tensor.layout != torch.strided or tensor.device.type == "meta":
            raise ValueError("layer profiling requires materialized strided tensors")
        storage = tensor.untyped_storage()
        if storage.nbytes():
            storages[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return storages


def module_storage_bytes(module: nn.Module) -> int:
    """Count registered unique storages, including packed buffers and tied views."""
    return sum(_storages(module).values())


def _transfer_bytes(module: nn.Module) -> int:
    # CUDA allocator rounds requests to 512 bytes by default. Reserve also
    # covers allocator policy differences and workspaces; actual deltas win.
    return sum((tensor.numel() * tensor.element_size() + 511) // 512 * 512
               for tensor in (*module.parameters(), *module.buffers()))


def rebalance_layers(layers: Sequence[nn.Module], ceilings: Sequence[DeviceCeiling]) -> RebalanceResult:
    """Load contiguous GPU prefixes then spill to CPU, preserving layer order.

    Inputs are materialized CPU layers; this mutates their placement. Only
    registered parameters/buffers are profiled. Cross-layer storage ties are
    rejected, since moving either tied layer would invalidate independent
    placement. GPU allocation failures are explicitly recorded after restoring
    the affected layer to CPU; non-OOM failures propagate.
    """
    if not layers or not all(isinstance(layer, nn.Module) for layer in layers):
        raise ValueError("layers must be a nonempty sequence of nn.Module")
    if not all(isinstance(ceiling, DeviceCeiling) for ceiling in ceilings):
        raise ValueError("ceilings must contain DeviceCeiling entries")
    names = [str(torch.device(ceiling.device)) for ceiling in ceilings]
    if len(set(names)) != len(names):
        raise ValueError("CUDA device ceilings must be unique")
    seen = set()
    for layer in layers:
        storage = _storages(layer)
        if any(device != "cpu" for device, _ in storage):
            raise ValueError("layers must start on CPU")
        if seen.intersection(storage):
            raise ValueError("cross-layer shared storage cannot be independently placed")
        seen.update(storage)
    used = {name: 0 for name in names}
    measurements = []
    index = 0
    for layer_index, layer in enumerate(layers):
        storage_bytes = module_storage_bytes(layer)
        predicted = _transfer_bytes(layer)
        reason = "no CUDA capacity; CPU spill"
        placed = False
        while index < len(ceilings):
            ceiling = ceilings[index]
            device = names[index]
            torch.cuda.synchronize(device)
            live_free, _ = torch.cuda.mem_get_info(device)
            available = min(ceiling.max_bytes - used[device],
                            max(0, live_free - ceiling.reserve_bytes))
            if predicted > available:
                reason = f"{device}: estimated {predicted} bytes exceeds remaining {available}"
                index += 1
                continue
            before = torch.cuda.memory_allocated(device)
            try:
                layer.to(device)
                torch.cuda.synchronize(device)
            except torch.cuda.OutOfMemoryError:
                layer.to("cpu")
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                reason = f"{device}: CUDA OOM during load; layer restored to CPU"
                # Later layers also spill; never retry an OOM on this device.
                index = len(ceilings)
                break
            allocated = torch.cuda.memory_allocated(device) - before
            if allocated < 0:
                layer.to("cpu")
                raise RuntimeError("concurrent CUDA allocations invalidated layer measurement")
            if used[device] + allocated > ceiling.max_bytes:
                layer.to("cpu")
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                reason = f"{device}: measured allocation exceeded ceiling; restored to CPU"
                index += 1
                continue
            used[device] += allocated
            measurements.append(LayerMeasurement(layer_index, device, storage_bytes,
                                                 allocated, "measured CUDA allocation"))
            placed = True
            break
        if not placed:
            measurements.append(LayerMeasurement(layer_index, "cpu", storage_bytes, 0, reason))
    return RebalanceResult(tuple(layers), tuple(measurements), used)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("ATLAS-405 smoke requires a real CUDA device")
    torch.manual_seed(405)
    layers = [nn.Linear(128, 128, bias=False) for _ in range(3)]
    input = torch.randn(2, 128)
    with torch.no_grad():
        expected = input
        for layer in layers:
            expected = layer(expected)
    limit = module_storage_bytes(layers[0])
    result = rebalance_layers(layers, [DeviceCeiling("cuda:0", limit)])
    if result.used_bytes["cuda:0"] > limit:
        raise AssertionError("VRAM ceiling exceeded")
    if [record.device for record in result.measurements] != ["cuda:0", "cpu", "cpu"]:
        raise AssertionError("tight ceiling did not spill the remaining layers")
    with torch.no_grad():
        actual = input
        for layer in result.layers:
            actual = layer(actual.to(next(layer.parameters()).device))
    if not torch.allclose(actual.cpu(), expected, atol=1e-6, rtol=1e-5):
        raise AssertionError("offload changed layer outputs")
    print(result.to_dict())
    print("ATLAS_405_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
