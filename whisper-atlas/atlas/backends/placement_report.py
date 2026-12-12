"""GPU placement diagnostics reporter (ATLAS-139).

Turns a :class:`~atlas.memory.vram_planner.SplitPlan` into a report with the
per-layer device assignment, resident GPU MB per device, CPU MB and KV-cache MB.

Crucially it keeps two numbers apart that people routinely conflate:

* **virtual mmap size** - address space of the memory-mapped weight file(s).  It
  is file-backed, costs no VRAM and is not "used" memory.
* **physical VRAM** - bytes actually resident on a GPU (weights placed there
  plus its share of the KV cache).

The mapped file can be many GB while physical VRAM is much smaller (or the file
may be quantized differently from what is resident), so the two are reported
side by side and never summed.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable, Mapping

from atlas.memory.vram_planner import MB, SplitPlan, weight_bytes


def mmap_bytes_from_files(paths: Iterable[str | os.PathLike]) -> int:
    """Virtual size of mapping every file in ``paths`` (their on-disk sizes; nothing is read)."""
    return sum(os.path.getsize(p) for p in paths)


def _mb(n: float) -> float:
    return round(n / MB, 2)


@dataclass
class PlacementReport:
    dtype: str
    layers: list[dict]                       # one row per transformer layer + embed + head
    devices: dict[str, dict]                 # per GPU: weights/kv/resident MB, layers, budget, headroom
    cpu: dict[str, float]                    # weights_mb / kv_mb / resident_mb
    virtual_mmap_mb: float                   # file-backed address space (NOT VRAM)
    physical_vram_mb: float                  # sum of resident MB over GPUs
    measured_vram_mb: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def total_kv_mb(self) -> float:
        return round(sum(d["kv_mb"] for d in self.devices.values()) + self.cpu["kv_mb"], 2)

    def to_dict(self) -> dict:
        return {"dtype": self.dtype, "layers": self.layers, "devices": self.devices, "cpu": self.cpu,
                "virtual_mmap_mb": self.virtual_mmap_mb, "physical_vram_mb": self.physical_vram_mb,
                "total_kv_mb": self.total_kv_mb, "measured_vram_mb": self.measured_vram_mb, "notes": self.notes}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def render_text(self) -> str:
        out = [f"Placement report ({self.dtype})", ""]
        out.append(f"{'layer':<8}{'device':<10}{'weights MB':>12}{'KV MB':>10}")
        for r in self.layers:
            out.append(f"{r['name']:<8}{r['device']:<10}{r['weight_mb']:>12.2f}{r['kv_mb']:>10.2f}")
        out += ["", f"{'device':<10}{'layers':>7}{'weights':>11}{'KV':>9}{'resident':>11}{'budget':>10}{'headroom':>10}"]
        for n, d in self.devices.items():
            out.append(f"{n:<10}{d['layers']:>7}{d['weights_mb']:>11.1f}{d['kv_mb']:>9.1f}{d['resident_mb']:>11.1f}"
                       f"{d['budget_mb']:>10.1f}{d['headroom_mb']:>10.1f}")
        c = self.cpu
        out.append(f"{'cpu':<10}{c['layers']:>7}{c['weights_mb']:>11.1f}{c['kv_mb']:>9.1f}{c['resident_mb']:>11.1f}")
        out += ["", f"physical VRAM (resident on GPUs): {self.physical_vram_mb:.1f} MB",
                f"virtual mmap (file-backed, not VRAM): {self.virtual_mmap_mb:.1f} MB",
                f"CPU resident: {c['resident_mb']:.1f} MB    total KV: {self.total_kv_mb:.1f} MB"]
        for dev, meas in self.measured_vram_mb.items():
            planned = self.devices[dev]["resident_mb"]
            out.append(f"measured {dev}: {meas:.1f} MB (planned {planned:.1f}, delta {meas - planned:+.1f})")
        out += [f"note: {n}" for n in self.notes]
        return "\n".join(out)


def build_report(plan: SplitPlan, *, mmap_bytes: int = 0, measured_vram_bytes: Mapping[str, int] | None = None) -> PlacementReport:
    """Build a report from a plan.

    ``mmap_bytes``: virtual size of the mapped weight file(s) (see :func:`mmap_bytes_from_files`).
    ``measured_vram_bytes``: optional per-device bytes from the real allocator, compared with the plan.
    """
    if mmap_bytes < 0:
        raise ValueError("mmap_bytes must be >= 0")
    sh = plan.shape
    rows: list[dict] = []
    embed_b = weight_bytes(sh.embed_params(), plan.dtype)
    head_b = weight_bytes(sh.head_params(), plan.dtype)
    rows.append({"name": "embed", "device": plan.embed_device, "weight_mb": _mb(embed_b), "kv_mb": 0.0})
    for i, dev in enumerate(plan.layer_device):
        rows.append({"name": f"L{i}", "device": dev, "weight_mb": _mb(plan.layer_bytes), "kv_mb": _mb(plan.kv_bytes_layer)})
    rows.append({"name": "head", "device": plan.head_device, "weight_mb": _mb(head_b), "kv_mb": 0.0})

    # accumulate exact bytes (not the rounded row values) per device
    acc: dict[str, dict[str, int]] = {n: {"w": 0, "kv": 0, "layers": 0} for n in plan.budget_bytes}
    acc.setdefault("cpu", {"w": 0, "kv": 0, "layers": 0})
    acc[plan.embed_device]["w"] += embed_b
    acc[plan.head_device]["w"] += head_b
    for dev in plan.layer_device:
        a = acc[dev]; a["w"] += plan.layer_bytes; a["kv"] += plan.kv_bytes_layer; a["layers"] += 1

    devices: dict[str, dict] = {}
    for name, a in acc.items():
        if name == "cpu":
            continue
        resident = a["w"] + a["kv"]
        budget = plan.budget_bytes[name]
        devices[name] = {"layers": a["layers"], "weights_mb": _mb(a["w"]), "kv_mb": _mb(a["kv"]),
                         "resident_mb": _mb(resident), "budget_mb": _mb(budget), "headroom_mb": _mb(budget - resident)}
    c = acc["cpu"]
    cpu = {"layers": c["layers"], "weights_mb": _mb(c["w"]), "kv_mb": _mb(c["kv"]), "resident_mb": _mb(c["w"] + c["kv"])}
    physical = _mb(sum(a["w"] + a["kv"] for n, a in acc.items() if n != "cpu"))

    notes: list[str] = []
    if mmap_bytes and _mb(mmap_bytes) != physical:
        notes.append(f"virtual mmap ({_mb(mmap_bytes)} MB) differs from physical VRAM ({physical} MB): "
                     "mapped file pages are file-backed and are not VRAM")
    notes += list(plan.warnings)
    measured = {k: _mb(v) for k, v in (measured_vram_bytes or {}).items()}
    unknown = set(measured) - set(devices)
    if unknown:
        raise ValueError(f"measured VRAM for unknown device(s): {sorted(unknown)}")
    return PlacementReport(plan.dtype, rows, devices, cpu, _mb(mmap_bytes), physical, measured, notes)
