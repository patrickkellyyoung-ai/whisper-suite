"""ATLAS-123: CPU execution micro-benchmark.

Measures, for the F32 and Q8_0 golden GGUF models:
  * load time (median of repeated parse + ``CpuNativeBackend.load_model``)
  * RAM (process working set after load, and delta vs the pre-load baseline)
  * prompt tok/s and decode tok/s through the backend forward pass

Honesty rule: while the native ``atlas_cpu_*`` FFI (ATLAS-117) is unbuilt,
prompt/decode throughput are reported as ``null`` with an explicit
``unavailable_reason`` — never estimated, never fabricated in Python. When
the FFI is present the same fields are timed measurements (median of reps).

Usage:
    python tests/bench_cpu_kernels.py [--out report.json] [--reps 5]
Emits the JSON report to stdout, optionally writes it to --out, prints
``ATLAS-123 PASS`` on success, exits 0 only with a complete report.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import platform
import statistics
import sys
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from fixture_helpers import golden_path, load_reference  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402

MODELS = {"f32": "model_f32.gguf", "q8_0": "model_q8_0.gguf"}


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def rss_mb() -> float:
    psapi = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PMC()
    counters.cb = ctypes.sizeof(_PMC)
    if not psapi.K32GetProcessMemoryInfo(psapi.GetCurrentProcess(),
                                         ctypes.byref(counters), counters.cb):
        raise OSError("K32GetProcessMemoryInfo failed")
    return counters.WorkingSetSize / (1024 * 1024)


def cpu_info() -> dict:
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
    }


def _timed_load_ms(path: Path, backend: CpuNativeBackend, reps: int) -> float:
    times = []
    for _ in range(reps):
        gc.collect()
        t0 = time.perf_counter()
        source = GGUFSource(path)
        handle = backend.load_model(source, {"device": "cpu"})
        times.append((time.perf_counter() - t0) * 1000.0)
        backend.unload_model(handle)
        del handle, source
    return statistics.median(times)


def _ram_after_load_mb(path: Path, backend: CpuNativeBackend) -> float:
    gc.collect()
    source = GGUFSource(path)
    handle = backend.load_model(source, {"device": "cpu"})
    try:
        return rss_mb()
    finally:
        backend.unload_model(handle)
        del handle, source
        gc.collect()


def _throughput(backend: CpuNativeBackend, path: Path, prompt: list[int],
                reps: int) -> tuple[float | None, float | None, str | None]:
    """(prompt_tok_s, decode_tok_s, unavailable_reason) — honest nulls if no FFI."""
    if not backend.is_available():
        return None, None, ("native atlas_cpu_* FFI unavailable (ATLAS-117 unbuilt); "
                            "throughput not measured rather than fabricated")
    source = GGUFSource(path)
    handle = backend.load_model(source, {"device": "cpu"})
    try:
        # prompt: time a forward over the full prompt; decode: time single-token
        # forwards of the golden greedy continuation length.
        t0 = time.perf_counter()
        for _ in range(reps):
            backend.forward(handle, list(prompt))
        prompt_s = (time.perf_counter() - t0) / reps
        decode_tokens = [14] * 8
        t0 = time.perf_counter()
        for tok in decode_tokens * reps:
            backend.forward(handle, [tok])
        decode_s = (time.perf_counter() - t0) / (len(decode_tokens) * reps)
        return len(prompt) / prompt_s, 1.0 / decode_s, None
    finally:
        backend.unload_model(handle)
        del handle, source
        gc.collect()


def run_benchmark(reps: int = 5) -> dict:
    backend = CpuNativeBackend()
    ref = load_reference()
    prompt = list(ref["prompt_ids"])
    baseline_mb = rss_mb()
    models: dict[str, dict] = {}
    for key, rel in MODELS.items():
        path = golden_path(rel)
        load_ms = _timed_load_ms(path, backend, reps)
        ram_mb = _ram_after_load_mb(path, backend)
        prompt_tok_s, decode_tok_s, reason = _throughput(backend, path, prompt, reps)
        models[key] = {
            "file": rel,
            "bytes": path.stat().st_size,
            "load_ms_median": round(load_ms, 3),
            "ram_mb_after_load": round(ram_mb, 2),
            "ram_delta_mb_vs_baseline": round(ram_mb - baseline_mb, 2),
            "prompt_tok_s": (round(prompt_tok_s, 3) if prompt_tok_s is not None else None),
            "decode_tok_s": (round(decode_tok_s, 3) if decode_tok_s is not None else None),
            "throughput_unavailable_reason": reason,
        }
    return {
        "benchmark": "atlas_cpu_kernels",
        "ticket": "ATLAS-123",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "cpu": cpu_info(),
        "backend": backend.device_info(),
        "baseline_ram_mb": round(baseline_mb, 2),
        "reps": reps,
        "prompt_tokens": prompt,
        "models": models,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ATLAS CPU kernel micro-benchmark (honest JSON)")
    ap.add_argument("--out", default=None, help="also write JSON report to this path")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args(list(argv) if argv is not None else None)
    report = run_benchmark(reps=max(1, args.reps))
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print("ATLAS-123 PASS: honest JSON benchmark report emitted (load ms, RAM MB, CPU info; "
          "tok/s measured or explicitly null)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
