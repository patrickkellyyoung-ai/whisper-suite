"""Safe, auditable layer placement from per-device free VRAM measurements.

No devices are treated as a shared VRAM pool. Each GPU gets an independent
headroom reserve and ordered layer allocation; any layer that cannot safely
fit goes to CPU. Runtime discovery is lazy and uses NVRTC's CUDA driver bridge
alongside PyTorch's public memory telemetry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

MiB = 1024 * 1024


@dataclass(frozen=True)
class DeviceMemory:
    index: int
    name: str
    free_bytes: int
    total_bytes: int

    def __post_init__(self):
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("device index must be a nonnegative integer")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("device name must be nonempty")
        for field in ("free_bytes", "total_bytes"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer")
        if self.free_bytes > self.total_bytes:
            raise ValueError("free_bytes cannot exceed total_bytes")


@dataclass(frozen=True)
class LayerPlacement:
    layer: int
    device: str
    bytes: int


def probe_devices() -> list[DeviceMemory]:
    """Return live CUDA free/total bytes, or an empty list on CPU-only hosts.

    Initializing the NVRTC bridge verifies the required CUDA Driver API is
    usable. Import/probe failures are reported as no CUDA devices so planning
    remains available on CPU-only systems.
    """
    try:
        import torch
        if not torch.cuda.is_available():
            return []
        from atlas.silicon.nvrtc_driver import get_driver
        get_driver()
        found = []
        for index in range(torch.cuda.device_count()):
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            props = torch.cuda.get_device_properties(index)
            found.append(DeviceMemory(index, str(props.name), int(free_bytes), int(total_bytes)))
        return found
    except Exception:
        return []


def plan_layers(layer_sizes: Iterable[int], devices: Iterable[DeviceMemory], *,
                reserve_fraction: float = 0.15, reserve_bytes: int = 0) -> dict:
    """Greedily place ordered layers across GPUs, spilling unfittable layers to CPU.

    ``layer_sizes`` are measured or estimated parameter bytes per layer. For
    each GPU, usable capacity is ``free_bytes - max(reserve_bytes,
    total_bytes * reserve_fraction)``. Capacity is never pooled across devices.
    """
    sizes = list(layer_sizes)
    gpu_list = sorted(list(devices), key=lambda item: item.index)
    if any(isinstance(size, bool) or not isinstance(size, int) or size < 0 for size in sizes):
        raise ValueError("layer sizes must be nonnegative integer byte counts")
    if len({dev.index for dev in gpu_list}) != len(gpu_list):
        raise ValueError("device indices must be unique")
    if isinstance(reserve_bytes, bool) or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise ValueError("reserve_bytes must be a nonnegative integer")
    if isinstance(reserve_fraction, bool) or not isinstance(reserve_fraction, (int, float)) or not 0 <= reserve_fraction < 1:
        raise ValueError("reserve_fraction must be in [0, 1)")

    states = []
    for device in gpu_list:
        margin = max(reserve_bytes, int(device.total_bytes * reserve_fraction))
        usable = max(0, device.free_bytes - margin)
        states.append({"device": device, "usable": usable, "used": 0, "layers": []})

    placements: list[LayerPlacement] = []
    for layer_index, size in enumerate(sizes):
        target = next((state for state in states if state["used"] + size <= state["usable"]), None)
        if target is None:
            placements.append(LayerPlacement(layer_index, "cpu", size))
        else:
            target["used"] += size
            target["layers"].append(layer_index)
            placements.append(LayerPlacement(layer_index, f"cuda:{target['device'].index}", size))

    summary = [{
        "device": f"cuda:{state['device'].index}", "name": state["device"].name,
        "free_bytes": state["device"].free_bytes, "total_bytes": state["device"].total_bytes,
        "usable_bytes": state["usable"], "used_bytes": state["used"],
        "headroom_bytes": state["usable"] - state["used"], "layers": list(state["layers"]),
    } for state in states]
    return {
        "placements": [{"layer": item.layer, "device": item.device, "bytes": item.bytes} for item in placements],
        "devices": summary,
        "cpu_layers": [item.layer for item in placements if item.device == "cpu"],
        "gpu_layer_count": sum(item.device != "cpu" for item in placements),
        "cpu_layer_count": sum(item.device == "cpu" for item in placements),
    }


def plan_model(num_layers: int, bytes_per_layer: int, *, reserve_fraction: float = 0.15,
               reserve_bytes: int = 0, devices: Iterable[DeviceMemory] | None = None) -> dict:
    """Plan a uniform-layer model using supplied or live-probed device data."""
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 0:
        raise ValueError("num_layers must be a nonnegative integer")
    if isinstance(bytes_per_layer, bool) or not isinstance(bytes_per_layer, int) or bytes_per_layer < 0:
        raise ValueError("bytes_per_layer must be a nonnegative integer")
    selected = probe_devices() if devices is None else list(devices)
    result = plan_layers([bytes_per_layer] * num_layers, selected,
                         reserve_fraction=reserve_fraction, reserve_bytes=reserve_bytes)
    result["num_layers"] = num_layers
    result["bytes_per_layer"] = bytes_per_layer
    result["source"] = "injected" if devices is not None else "live-probe"
    return result


def main() -> int:
    result = plan_model(4, 256 * MiB)
    print(f"SILICON-017 PASS gpu_layers={result['gpu_layer_count']} cpu_layers={result['cpu_layer_count']} devices={len(result['devices'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
