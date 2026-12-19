"""Real managed payload allocation, Windows process RSS/peak RSS and region cleanup."""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
import weakref
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.memory import MemoryTracker


@dataclass(frozen=True)
class ResidentMemory:
    rss_bytes: int
    process_peak_rss_bytes: int


def resident_memory() -> ResidentMemory:
    if os.name != "nt":
        raise RuntimeError("native RSS measurement in this benchmark currently requires Windows")
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return ResidentMemory(counters.WorkingSetSize, counters.PeakWorkingSetSize)


@dataclass
class _Payload:
    data: bytearray


def run_benchmark(iterations: int = 3, objects: int = 64, bytes_per_object: int = 65_536) -> dict:
    for name, value in (("iterations", iterations), ("objects", objects), ("bytes_per_object", bytes_per_object)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if objects * bytes_per_object > 256 * 1024 * 1024:
        raise ValueError("live payload budget exceeds the benchmark's 256 MiB safety bound")
    gc.collect()
    baseline = resident_memory()
    tracker = MemoryTracker()
    cycles = []
    expected_checksum = sum(index % 251 for index in range(objects)) * bytes_per_object
    for iteration in range(iterations):
        references = []
        started = time.perf_counter()
        with tracker.scope(f"memory-benchmark-{iteration}") as region:
            for index in range(objects):
                payload = _Payload(bytearray((index % 251,)) * bytes_per_object)
                references.append(weakref.ref(payload))
                region.allocate(payload, size=bytes_per_object, label=f"payload-{index}")
                del payload
            allocation_ms = (time.perf_counter() - started) * 1000
            checksum = sum(sum(reference().data) for reference in references)
            if checksum != expected_checksum:
                raise RuntimeError("allocated payload checksum does not match the independent expected value")
            allocated = resident_memory()
            live_stats = tracker.stats
            cleanup_started = time.perf_counter()
        cleanup_ms = (time.perf_counter() - cleanup_started) * 1000
        tracker.assert_no_leaks()
        retained = sum(reference() is not None for reference in references)
        if retained:
            raise RuntimeError(f"{retained} real payload objects remain alive after scope exit")
        gc.collect()
        after = resident_memory()
        cycles.append({
            "iteration": iteration,
            "allocation_ms": round(allocation_ms, 4),
            "cleanup_ms": round(cleanup_ms, 4),
            "payload_checksum": checksum,
            "live_payload_bytes": live_stats.live_bytes,
            "live_objects_during": live_stats.live_objects,
            "retained_payload_objects_after": retained,
            "allocated_memory": asdict(allocated),
            "after_cleanup_memory": asdict(after),
        })
    return {
        "iterations": iterations,
        "objects_per_iteration": objects,
        "bytes_per_object": bytes_per_object,
        "baseline_memory": asdict(baseline),
        "cycles": cycles,
        "managed_stats": asdict(tracker.stats),
        "rss_source": "Windows GetProcessMemoryInfo; peak is process-lifetime, not isolated-run peak",
        "accounting": "managed bytes count payload storage; OS RSS includes runtime/allocator overhead",
        "cleanup_verified": True,
        "rss_note": "freed objects do not guarantee RSS decreases; allocator/OS caching is not a managed leak",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--objects", type=int, default=64)
    parser.add_argument("--bytes-per-object", type=int, default=65_536)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(args.iterations, args.objects, args.bytes_per_object)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    print("WHISP_153_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
