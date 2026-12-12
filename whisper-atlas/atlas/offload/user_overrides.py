"""Strict per-model GPU placement and expert-cache overrides."""
from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _count(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _devices(devices: Sequence[str]) -> tuple[str, ...]:
    if isinstance(devices, (str, bytes)):
        raise ValueError("GPU devices must be a sequence of explicit cuda:N IDs")
    result = tuple(devices)
    if any(not isinstance(device, str) or not re.fullmatch(r"cuda:(0|[1-9]\d*)", device)
           for device in result):
        raise ValueError("GPU device IDs must be explicit cuda:N names")
    if len(set(result)) != len(result):
        raise ValueError("GPU device IDs must be unique")
    return result


@dataclass(frozen=True)
class OffloadOverrides:
    gpu_layers: int | None = None
    gpu_split: Sequence[float] | None = None
    gpu_devices: Sequence[str] | None = None
    expert_cache_mb: int = 0

    def __post_init__(self) -> None:
        if self.gpu_layers is not None:
            _count("gpu_layers", self.gpu_layers)
        _count("expert_cache_mb", self.expert_cache_mb)
        if self.gpu_devices is not None:
            object.__setattr__(self, "gpu_devices", _devices(self.gpu_devices))
        if self.gpu_split is not None:
            if isinstance(self.gpu_split, (str, bytes)):
                raise ValueError("gpu_split must be numeric weights")
            split = tuple(self.gpu_split)
            if not split or any(
                isinstance(weight, bool) or not isinstance(weight, (int, float))
                or not math.isfinite(weight) or weight < 0 for weight in split
            ):
                raise ValueError("gpu_split weights must be finite non-negative numbers")
            if not math.isfinite(sum(split)) or sum(split) <= 0:
                raise ValueError("gpu_split weights must have a finite positive sum")
            if self.gpu_devices is not None and len(split) != len(self.gpu_devices):
                raise ValueError("gpu_split must match gpu_devices")
            object.__setattr__(self, "gpu_split", split)


def apply_offload_overrides(
    total_layers: int, overrides: OffloadOverrides, available_devices: Sequence[str],
) -> dict:
    """Resolve exact contiguous layer assignments; never silently clamp a request."""
    _count("total_layers", total_layers)
    available = _devices(available_devices)
    devices = available if overrides.gpu_devices is None else tuple(overrides.gpu_devices)
    unknown = set(devices) - set(available)
    if unknown:
        raise ValueError(f"requested GPU device IDs are unavailable: {sorted(unknown)}")
    gpu_layers = (total_layers if devices else 0) if overrides.gpu_layers is None else overrides.gpu_layers
    if gpu_layers > total_layers:
        raise ValueError("gpu_layers cannot exceed the model's layer count")
    if gpu_layers and not devices:
        raise ValueError("gpu_layers requires at least one available GPU")
    if overrides.gpu_split is not None and len(overrides.gpu_split) != len(devices):
        raise ValueError("gpu_split must match the selected GPU device count")
    weights = tuple(overrides.gpu_split) if overrides.gpu_split is not None else (1.0,) * len(devices)
    split = [weight / sum(weights) for weight in weights]
    exact = [gpu_layers * fraction for fraction in split]
    counts = [math.floor(value) for value in exact]
    remainder = gpu_layers - sum(counts)
    order = sorted(range(len(devices)), key=lambda index: (-(exact[index] - counts[index]), index))
    for index in order[:remainder]:
        counts[index] += 1
    layer_devices = [device for device, count in zip(devices, counts) for _ in range(count)]
    layer_devices.extend(["cpu"] * (total_layers - gpu_layers))
    return {
        "gpu_layers": gpu_layers, "cpu_layers": total_layers - gpu_layers,
        "gpu_split": dict(zip(devices, split)), "layers_per_device": dict(zip(devices, counts)),
        "layer_devices": layer_devices,
        "expert_cache_bytes": overrides.expert_cache_mb * 1024 * 1024,
        "scope": "explicit placement request; planner must still enforce live memory budgets",
    }


def main() -> int:
    import unittest

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[2] / "tests"), pattern="test_offload_overrides.py",
    ))
    if not result.wasSuccessful():
        return 1
    print("ATLAS-413 PASS: exact profile GPU counts/splits, expert cache and invalid device guards verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
