"""Hybrid allocation reports with explicit measurement scope and provenance."""
from __future__ import annotations

import mmap
import sys
from pathlib import Path
from typing import Iterable, Mapping

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from atlas.diagnostics import ESTIMATED, MEASURED, UNAVAILABLE, Tagged
from atlas.memory.diagnostics import memory_snapshot

_CATEGORIES = ("weights", "kv_pages", "expert_cache")


def _storages(tensors: Iterable[torch.Tensor]) -> dict[tuple[str, int, int], int]:
    storages = {}
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("diagnostic allocations must be torch tensors")
        if tensor.device.type not in ("cpu", "cuda"):
            raise ValueError(f"unsupported allocation device {tensor.device}")
        storage = tensor.untyped_storage()
        size = storage.nbytes()
        key = (str(tensor.device), storage.data_ptr(), size)
        storages[key] = size
    return storages


def offload_snapshot(
    *, weights: Iterable[torch.Tensor] = (), kv_pages: Iterable[torch.Tensor] = (),
    expert_cache: Iterable[torch.Tensor] = (), mappings: Iterable[mmap.mmap] = (),
    estimates: Mapping[str, Mapping[str, int]] | None = None,
) -> dict:
    """Report supplied live tensor storage, not logical view size or planned residency.

    CPU per-weight residency cannot be derived from storage size: pages can be
    swapped. Report it unavailable while reporting actual process RSS separately.
    Categories may overlap; the union is deduplicated by device/storage address.
    """
    categories = {
        "weights": _storages(weights),
        "kv_pages": _storages(kv_pages),
        "expert_cache": _storages(expert_cache),
    }
    measured = memory_snapshot(mappings)
    devices = ["cpu", *measured["gpu"]]
    planned = {device: dict(values) for device, values in (estimates or {}).items()}
    for device, values in planned.items():
        if device not in devices:
            raise ValueError(f"estimate refers to unavailable device {device}")
        for name, size in values.items():
            if name not in _CATEGORIES:
                raise ValueError(f"unknown estimate category {name}")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError("estimated bytes must be non-negative integers")
    union = {}
    for allocations in categories.values():
        union.update(allocations)
    report = {}
    for device in devices:
        counts = {
            name: sum(size for key, size in allocations.items() if key[0] == device)
            for name, allocations in categories.items()
        }
        row = {
            f"{name}_allocated_bytes": Tagged(
                size, MEASURED, "supplied live tensor storage; views deduplicated",
            ).to_dict()
            for name, size in counts.items()
        }
        row["unique_component_bytes"] = Tagged(
            sum(size for key, size in union.items() if key[0] == device),
            MEASURED, "union of supplied allocations; overlapping categories counted once",
        ).to_dict()
        row["resident_weights_bytes"] = (
            Tagged(None, UNAVAILABLE, "CPU storage allocation does not measure per-weight physical residency")
            if device == "cpu" else
            Tagged(counts["weights"], MEASURED, "supplied CUDA weight allocations")
        ).to_dict()
        row["estimates"] = {
            f"{name}_bytes": Tagged(size, ESTIMATED, "caller-supplied plan; not a measured allocation").to_dict()
            for name, size in planned.get(device, {}).items()
        }
        if device != "cpu":
            row["process_allocator_bytes"] = Tagged(
                measured["gpu"][device]["allocated_bytes"], MEASURED,
                "whole process PyTorch CUDA allocator; includes component allocations",
            ).to_dict()
        report[device] = row
    return {
        "devices": report,
        "mmap_virtual_bytes": Tagged(
            measured["mmap_virtual_bytes"], MEASURED,
            "supplied live mappings; virtual address space, not physical RAM or VRAM",
        ).to_dict(),
        "cpu_resident_bytes": Tagged(
            measured["cpu_resident_bytes"], MEASURED, "whole process RSS, not per-model residency",
        ).to_dict(),
        "scope": "component storage, process residency and estimates are separate and not additive",
    }


def main() -> int:
    import unittest

    suite = unittest.defaultTestLoader.discover(
        str(Path(__file__).resolve().parents[2] / "tests"), pattern="test_offload_diagnostics.py",
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-414 PASS: live CPU/dual-GPU allocations, KV pages, experts, mmap and estimates distinguished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
