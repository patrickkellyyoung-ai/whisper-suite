"""ATLAS-122: CPU memory-release leak test.

Loads and unloads the golden model 25 times through ``CpuNativeBackend``
(real GGUF ``TensorSource`` over ``model_f32.gguf``), checking after every
cycle that:

* the backend's outstanding allocator bytes return to exactly 0 (sum of
  tensor bytes over live handles — the Python-side accounting for this
  backend; the Rust allocator counter arrives with ATLAS-113), and
* process RSS (working-set size via ``K32GetProcessMemoryInfo``) stabilizes:
  the range across the post-warmup cycles stays within a bounded band and
  the final cycle is not higher than the post-warmup median by more than
  that band. The full RSS series is printed by the test for audit.

Handles and sources are dropped and gc'd each cycle. No weight files are
copied or modified (the source parses headers by reading the fixture).
"""
from __future__ import annotations

import ctypes
import gc
import sys
from ctypes import wintypes
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

from atlas.backends.cpu_native import CpuNativeBackend  # noqa: E402
from fixture_helpers import golden_path  # noqa: E402
from test_cpu_q8_golden import GGUFSource  # noqa: E402

CYCLES = 25
WARMUP = 5
RSS_BAND_BYTES = 32 * 1024 * 1024  # post-warmup RSS range ceiling (Python arenas retained)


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


def rss_bytes() -> int:
    """Current working-set size of this process (Windows K32 API)."""
    psapi = ctypes.WinDLL("kernel32", use_last_error=True)
    handle = psapi.GetCurrentProcess()
    psapi.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.K32GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PMC()
    counters.cb = ctypes.sizeof(_PMC)
    if not psapi.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        raise OSError("K32GetProcessMemoryInfo failed")
    return int(counters.WorkingSetSize)


def outstanding_bytes(backend: CpuNativeBackend) -> int:
    """Tensor bytes held by live (not unloaded) backend handles."""
    total = 0
    for handle in backend._handles.values():  # white-box: allocator accounting is the point
        if not handle.unloaded:
            total += sum(t.nbytes for t in handle.source.list_tensors())
    return total


def test_load_unload_25_cycles_returns_allocator_to_zero():
    backend = CpuNativeBackend()
    rss_series: list[int] = []
    model_bytes = 0
    for cycle in range(CYCLES):
        source = GGUFSource(golden_path("model_f32.gguf"))
        model_bytes = sum(t.nbytes for t in source.list_tensors())
        handle = backend.load_model(source, {"device": "cpu"})
        assert outstanding_bytes(backend) == model_bytes, f"cycle {cycle}: loaded bytes"
        backend.unload_model(handle)
        assert outstanding_bytes(backend) == 0, f"cycle {cycle}: allocator not back to 0"
        assert backend.device_info()["live_handles"] == 0
        del handle, source
        gc.collect()
        rss_series.append(rss_bytes())

    print("RSS series (MiB):", [round(r / (1024 * 1024), 2) for r in rss_series])
    assert model_bytes > 400_000  # the real golden tensor payload, not a toy
    post = rss_series[WARMUP:]
    assert max(post) - min(post) <= RSS_BAND_BYTES, (
        f"RSS did not stabilize post-warmup: range "
        f"{(max(post) - min(post)) / (1024 * 1024):.2f} MiB over cycles {WARMUP}..{CYCLES - 1}")
    # No monotonic growth: second half's max within one band of first half's median.
    first_half = sorted(post[: len(post) // 2])
    median_first = first_half[len(first_half) // 2]
    assert max(post) - median_first <= RSS_BAND_BYTES


def test_unload_releases_exactly_the_loaded_bytes():
    backend = CpuNativeBackend()
    source = GGUFSource(golden_path("model_f32.gguf"))
    expected = sum(t.nbytes for t in source.list_tensors())
    h1 = backend.load_model(source, {"device": "cpu"})
    h2 = backend.load_model(source, {"device": "cpu"})
    assert outstanding_bytes(backend) == 2 * expected
    backend.unload_model(h1)
    assert outstanding_bytes(backend) == expected
    backend.unload_model(h2)
    assert outstanding_bytes(backend) == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: 25 load/unload cycles, allocator returns to 0 bytes every cycle, "
              "RSS stabilizes post-warmup")
        print("ATLAS-122 PASS: CPU memory-release leak test (25 cycles, allocator at 0 bytes)")
    raise SystemExit(rc)
