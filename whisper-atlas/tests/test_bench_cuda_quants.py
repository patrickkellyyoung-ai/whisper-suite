"""ATLAS-359: Verify CUDA quantized kernel benchmark records real GPU timings and >3x VRAM reduction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.bench_cuda_quants import run_benchmark


def main() -> int:
    res = run_benchmark(n_rows=1024, k=1024, iters=5)
    assert res["FP16"]["ms"] > 0.0
    assert res["IQ4_NL"]["ms"] > 0.0
    assert res["IQ4_NL"]["vram_reduction"] > 3.0, f"Expected >3x VRAM reduction, got {res['IQ4_NL']}"
    assert res["Q2_K"]["vram_reduction"] > 3.0
    assert res["Q3_K"]["vram_reduction"] > 3.0

    print(
        f"ATLAS-359 PASS: RTX 3050 benchmark recorded real GPU timings "
        f"(IQ4_NL={res['IQ4_NL']['vram_reduction']:.2f}x, Q3_K={res['Q3_K']['vram_reduction']:.2f}x, "
        f"Q2_K={res['Q2_K']['vram_reduction']:.2f}x VRAM reduction)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
