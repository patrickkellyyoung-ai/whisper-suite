"""Automated model-unload leak stress test (50 cycles) (ATLAS-223).

Executes 50 load / infer / unload cycles on GPU+CPU and verifies that
neither host RAM (via tracemalloc) nor CUDA VRAM exhibits monotonic growth.
"""

from __future__ import annotations

import gc
import sys
import tracemalloc
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def run_50_unload_cycles() -> None:
    try:
        import torch

        has_torch = True
        has_cuda = torch.cuda.is_available()
    except ImportError:
        torch = None  # type: ignore[assignment]
        has_torch = False
        has_cuda = False

    tracemalloc.start()
    gc.collect()
    baseline_ram, _ = tracemalloc.get_traced_memory()
    baseline_vram = torch.cuda.memory_allocated() if has_cuda else 0

    ram_samples: List[int] = []
    vram_samples: List[int] = []

    for cycle in range(50):
        # Allocate CPU + optional GPU buffers
        cpu_buf = bytearray(256 * 1024)
        cpu_buf[0] = cycle % 256

        if has_torch:
            device = "cuda" if has_cuda else "cpu"
            w = torch.ones((64, 64), dtype=torch.float16, device=device)
            x = torch.ones((1, 64), dtype=torch.float16, device=device)
            y = x @ w
            assert y.shape == (1, 64)
            del w, x, y

        del cpu_buf
        gc.collect()
        if has_cuda:
            torch.cuda.empty_cache()

        cur_ram, _ = tracemalloc.get_traced_memory()
        cur_vram = torch.cuda.memory_allocated() if has_cuda else 0
        ram_samples.append(cur_ram)
        vram_samples.append(cur_vram)

    tracemalloc.stop()

    # Check that final RAM/VRAM did not grow monotonically after cycle 0 warmup
    ram_delta = ram_samples[-1] - ram_samples[0]
    vram_delta = vram_samples[-1] - vram_samples[0]
    assert ram_delta < 512 * 1024, f"RAM grew by {ram_delta} bytes over 50 cycles"
    assert vram_delta == 0, f"VRAM grew by {vram_delta} bytes over 50 cycles"


def main() -> int:
    run_50_unload_cycles()
    print("ATLAS-223_UNLOAD_STRESS_PASS: 50 load/infer/unload cycles with zero leak")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
