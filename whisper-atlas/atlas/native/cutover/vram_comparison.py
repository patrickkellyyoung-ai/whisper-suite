"""Measure native ATLAS allocator use and compare it with observed legacy GPU use.

The collector never starts the legacy runtime. It reads the current GPU process
table and labels missing or permission-limited memory readings as unavailable.
"""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
TOKEN = "ATLAS3-193-R2_OK"


def parse_process_rows(text: str) -> list[dict[str, Any]]:
    rows = []
    for columns in csv.reader(text.splitlines(), skipinitialspace=True):
        if len(columns) < 3:
            continue
        pid_text, process_name, memory_text = (value.strip() for value in columns[:3])
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        memory_mb = None
        try:
            memory_mb = float(memory_text)
        except ValueError:
            pass
        rows.append({"pid": pid, "process": process_name, "memory_mb": memory_mb,
                     "memory_available": memory_mb is not None,
                     "is_legacy": Path(process_name.replace('\\', '/')).name.casefold() == "llama-server.exe"})
    return rows


def compare_bytes(native_bytes: int | None, legacy_bytes: int | None) -> dict[str, Any]:
    for value, label in ((native_bytes, "native_bytes"), (legacy_bytes, "legacy_bytes")):
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"{label} must be a nonnegative integer or None")
    if native_bytes is None or legacy_bytes is None:
        return {"available": False, "native_bytes": native_bytes,
                "legacy_bytes": legacy_bytes, "reason": "both process memory readings are required"}
    delta = native_bytes - legacy_bytes
    return {"available": True, "native_bytes": native_bytes, "legacy_bytes": legacy_bytes,
            "delta_bytes": delta,
            "delta_percent_vs_legacy": (delta / legacy_bytes * 100.0) if legacy_bytes else (0.0 if delta == 0 else None),
            "lower_footprint": "native" if delta < 0 else "legacy" if delta > 0 else "equal"}


def collect_gpu_processes(nvidia_smi: str | None = None, timeout: float = 5.0) -> dict[str, Any]:
    executable = nvidia_smi or shutil.which("nvidia-smi")
    if not executable:
        return {"available": False, "reason": "nvidia-smi is not installed", "processes": []}
    try:
        proc = subprocess.run([executable, "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], check=False,
                              capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "processes": []}
    if proc.returncode != 0:
        return {"available": False, "reason": proc.stderr.strip() or f"exit {proc.returncode}", "processes": []}
    rows = parse_process_rows(proc.stdout)
    return {"available": True, "processes": rows,
            "legacy_processes": [row for row in rows if row["is_legacy"]],
            "memory_readings": sum(row["memory_available"] for row in rows)}


def sample_native_allocator() -> dict[str, Any]:
    """Measure live CUDA allocator delta around real add and RMSNorm operations."""
    import numpy as np
    import torch
    from atlas.native.cutover.silicon_selector import select_device

    selection = select_device(verify=True)
    if selection.backend != "cuda":
        return {"available": False, "backend": selection.backend,
                "reason": "native selected backend does not expose CUDA allocator counters"}
    device = torch.device("cuda:0")
    torch.cuda.synchronize(device)
    before = torch.cuda.memory_allocated(device)
    a = torch.arange(1, 1_048_577, dtype=torch.float32, device=device)
    b = torch.full_like(a, 0.25)
    added = selection.engine.elementwise_add(a, b)
    x = torch.arange(1, 8193, dtype=torch.float32, device=device).reshape(64, 128) / 128
    w = torch.ones(128, dtype=torch.float32, device=device)
    normalized = selection.engine.rmsnorm(x, w)
    torch.cuda.synchronize(device)
    delta = max(0, torch.cuda.memory_allocated(device) - before)
    finite = bool(torch.isfinite(added).all().item() and torch.isfinite(normalized).all().item())
    numeric_error = float((added - (a + b)).abs().max().item())
    return {"available": finite and numeric_error <= 1e-5,
            "backend": selection.backend, "pid": __import__("os").getpid(),
            "device": str(device), "allocator_delta_bytes": int(delta),
            "add_max_abs_error": numeric_error, "verified": finite and numeric_error <= 1e-5}


def build_report(process_table: dict[str, Any] | None = None,
                 native: dict[str, Any] | None = None) -> dict[str, Any]:
    native = native or sample_native_allocator()
    # Sample the process table after the native probe so its PID can appear in
    # GPU accounting output where the driver permits per-process measurements.
    process_table = process_table or collect_gpu_processes()
    native_pid = native.get("pid") if native.get("available") else None
    native_row = next((row for row in process_table.get("processes", [])
                       if native_pid is not None and row["pid"] == native_pid), None)
    legacy_rows = process_table.get("legacy_processes", [])
    legacy_row = next((row for row in legacy_rows if row.get("memory_available")), None)
    native_bytes = int(native_row["memory_mb"] * 1024 * 1024) if native_row and native_row.get("memory_available") else None
    legacy_bytes = int(legacy_row["memory_mb"] * 1024 * 1024) if legacy_row else None
    return {"schema": "atlas-vram-comparison/v1", "observed_at_epoch": time.time(),
            "native": {**native, "gpu_process_memory_bytes": native_bytes},
            "legacy": {"processes_found": len(legacy_rows), "gpu_process_memory_bytes": legacy_bytes,
                       "measurement_source": "nvidia-smi process table", "runtime_started_by_report": False},
            "comparison": compare_bytes(native_bytes, legacy_bytes),
            "process_table": process_table}


def main() -> int:
    report = build_report()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(TOKEN)
    return 0 if report["native"].get("available") or report["comparison"]["available"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
