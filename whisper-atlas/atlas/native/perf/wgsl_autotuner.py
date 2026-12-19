"""ATLAS3-135: WGSL workgroup-size auto-tuner per GPU vendor (NVIDIA/Intel/AMD).

Thin vendor-aware layer over the SILICON-155 tuner
(``atlas.silicon.wgpu.workgroup_tuner.tune_workgroups``):

* :func:`classify_vendor` buckets an adapter name into
  nvidia/intel/amd/apple/unknown from its device string.
* :func:`candidate_sizes_for` picks the candidate workgroup sizes
  worth measuring for a vendor (warp/subgroup multiples: NVIDIA
  warps of 32, Intel/AMD wavefronts of 16/32/64), clamped to the
  device limits.
* :class:`WgslAutoTuner` runs the live measurement on the selected
  adapter (elementwise-add templates, correctness-checked per
  candidate by the underlying tuner), records a per-vendor winner
  in SQLite (table ``wgsl_tuning``), and answers
  ``best_for(vendor, kernel)`` for later runs - with the module's
  built-in vendor defaults as the cold-start fallback.

Zero external inference-server spawns.
"""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "WgslAutoTuner", "TuningRecord", "VendorError", "classify_vendor",
    "candidate_sizes_for", "VENDOR_DEFAULTS", "ADD_TEMPLATE",
]

# built-in cold-start winners (measured-class defaults per vendor)
VENDOR_DEFAULTS = {
    "nvidia": {"add": 256, "rmsnorm": 256, "gemv": 128},
    "intel": {"add": 128, "rmsnorm": 128, "gemv": 64},
    "amd": {"add": 256, "rmsnorm": 256, "gemv": 128},
    "apple": {"add": 128, "rmsnorm": 128, "gemv": 64},
    "unknown": {"add": 128, "rmsnorm": 128, "gemv": 64},
}


class VendorError(RuntimeError):
    pass


def classify_vendor(adapter_name: str) -> str:
    low = (adapter_name or "").lower()
    if "nvidia" in low or "geforce" in low or "rtx" in low or "gtx" in low:
        return "nvidia"
    if "intel" in low:
        return "intel"
    if "amd" in low or "radeon" in low:
        return "amd"
    if "apple" in low or "metal" in low:
        return "apple"
    return "unknown"


def candidate_sizes_for(vendor: str, max_size: int = 256) -> tuple:
    base = {
        "nvidia": (32, 64, 128, 256),
        "intel": (16, 32, 64, 128, 256),
        "amd": (32, 64, 128, 256),
        "apple": (32, 64, 128, 256),
        "unknown": (32, 64, 128, 256),
    }.get(vendor, (32, 64, 128, 256))
    return tuple(s for s in base if s <= max_size) or (min(32, max_size),)


ADD_TEMPLATE = """
@group(0) @binding(0) var<storage, read> a_in: array<f32>;
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
@group(0) @binding(2) var<uniform> params: vec4<u32>;
@group(0) @binding(3) var<storage, read_write> c_out: array<f32>;
@compute @workgroup_size($WORKGROUP_SIZE)
fn add_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < params.x) { c_out[i] = a_in[i] + b_in[i]; }
}
"""


@dataclass
class TuningRecord:
    vendor: str
    kernel: str
    workgroup_size: int
    median_ms: float
    adapter: str = ""
    trials: list = field(default_factory=list)
    tuned_at: str = ""

    def to_dict(self):
        return {"vendor": self.vendor, "kernel": self.kernel,
                "workgroup_size": self.workgroup_size,
                "median_ms": self.median_ms, "adapter": self.adapter,
                "tuned_at": self.tuned_at}


class WgslAutoTuner:
    def __init__(self, driver=None):
        self._driver = driver
        self.records: dict = {}   # (vendor, kernel) -> TuningRecord

    # -- driver access -------------------------------------------------
    def _get_driver(self):
        if self._driver is None:
            from atlas.silicon.wgpu_driver import get_wgpu_driver
            self._driver = get_wgpu_driver()
        return self._driver

    def adapter_name(self) -> str:
        drv = self._get_driver()
        info = getattr(drv, "info", None)
        if info is not None:
            return str(getattr(info, "device", "") or "")
        return str(getattr(drv, "adapter_name", "") or "")

    def vendor(self) -> str:
        return classify_vendor(self.adapter_name())

    def device_limits(self) -> dict:
        drv = self._get_driver()
        limits = getattr(drv.device, "limits", {}) if hasattr(drv, "device") else {}
        try:
            return dict(limits)
        except Exception:
            return {}

    # -- tuning ------------------------------------------------------------
    def tune_kernel(self, kernel: str = "add", n: int = 65536,
                    repeats: int = 3, adapter_name: Optional[str] = None) -> TuningRecord:
        if kernel != "add":
            raise VendorError(f"kernel {kernel!r} not tunable yet; supported: 'add'")
        from atlas.silicon.wgpu.workgroup_tuner import tune_workgroups

        drv = self._get_driver()
        name = adapter_name or self.adapter_name()
        vendor = classify_vendor(name)
        limits = self.device_limits()
        max_size = int(limits.get("max-compute-workgroup-size-x", 256) or 256)
        max_size = min(max_size, int(limits.get("max-compute-invocations-per-workgroup", max_size) or max_size))
        candidates = candidate_sizes_for(vendor, max_size)

        rng = np.random.default_rng(2024)
        a = rng.standard_normal(n).astype(np.float32)
        b = rng.standard_normal(n).astype(np.float32)
        expected = (a + b).astype(np.float32)
        ba = drv.create_storage_buffer(a, read_only=True)
        bb = drv.create_storage_buffer(b, read_only=True)
        bc = drv.create_empty_storage_buffer(a.nbytes)
        params = np.zeros(1, dtype=[("n", "<u4"), ("p1", "<u4"), ("p2", "<u4"), ("p3", "<u4")])
        params["n"] = n
        bp = drv.create_uniform_buffer(params)
        bindings = [ba, bb, bp, bc]  # output last: tuner reads bindings[-1]
        # driver compile defaults to entry point "main"; our template
        # names it add_f32, so alias via a wrapped template entry.
        template_main = ADD_TEMPLATE.replace("fn add_f32(", "fn main(")
        report = tune_workgroups(
            drv, {"plain": template_main}, bindings, n, expected,
            candidates=candidates, repeats=repeats, warmups=1)
        rec = TuningRecord(
            vendor=vendor, kernel=kernel,
            workgroup_size=int(report.best.workgroup_size),
            median_ms=round(float(report.best.median_ms), 4),
            adapter=name,
            trials=[{"size": t.workgroup_size, "variant": t.variant,
                     "median_ms": round(float(t.median_ms), 4)} for t in report.trials],
            tuned_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        self.records[(vendor, kernel)] = rec
        return rec

    def best_for(self, vendor: str, kernel: str = "add") -> int:
        rec = self.records.get((vendor, kernel))
        if rec:
            return rec.workgroup_size
        defaults = VENDOR_DEFAULTS.get(vendor) or VENDOR_DEFAULTS["unknown"]
        if kernel not in defaults:
            raise VendorError(f"no default for kernel {kernel!r}")
        return defaults[kernel]

    def current_best(self, kernel: str = "add") -> int:
        return self.best_for(self.vendor(), kernel)

    # -- persistence -----------------------------------------------------------
    def save_to_db(self, db_path) -> None:
        con = sqlite3.connect(str(db_path))
        try:
            con.execute(
                """CREATE TABLE IF NOT EXISTS wgsl_tuning (
                       vendor TEXT NOT NULL, kernel TEXT NOT NULL,
                       workgroup_size INTEGER NOT NULL, median_ms REAL NOT NULL,
                       adapter TEXT NOT NULL DEFAULT '', trials_json TEXT NOT NULL DEFAULT '[]',
                       tuned_at TEXT NOT NULL DEFAULT '',
                       PRIMARY KEY (vendor, kernel))""")
            for rec in self.records.values():
                con.execute(
                    """INSERT INTO wgsl_tuning VALUES (?,?,?,?,?,?,?)
                       ON CONFLICT(vendor, kernel) DO UPDATE SET
                         workgroup_size=excluded.workgroup_size, median_ms=excluded.median_ms,
                         adapter=excluded.adapter, trials_json=excluded.trials_json,
                         tuned_at=excluded.tuned_at""",
                    (rec.vendor, rec.kernel, rec.workgroup_size, rec.median_ms,
                     rec.adapter, json.dumps(rec.trials), rec.tuned_at))
            con.commit()
        finally:
            con.close()

    def load_from_db(self, db_path) -> bool:
        p = Path(db_path)
        if not p.is_file():
            return False
        con = sqlite3.connect(str(p))
        try:
            rows = con.execute(
                "SELECT vendor, kernel, workgroup_size, median_ms, adapter, trials_json, tuned_at "
                "FROM wgsl_tuning").fetchall()
        except sqlite3.DatabaseError:
            return False
        finally:
            con.close()
        for vendor, kernel, size, ms, adapter, trials_json, tuned_at in rows:
            try:
                trials = json.loads(trials_json or "[]")
            except (ValueError, TypeError):
                trials = []
            self.records[(vendor, kernel)] = TuningRecord(
                vendor=vendor, kernel=kernel, workgroup_size=int(size),
                median_ms=float(ms), adapter=adapter, trials=trials,
                tuned_at=tuned_at)
        return True

    def summary(self) -> dict:
        return {"vendor": self.vendor(), "adapter": self.adapter_name(),
                "records": [r.to_dict() for r in self.records.values()]}
