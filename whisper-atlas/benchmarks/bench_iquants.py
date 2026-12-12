"""I-Quant memory footprint & bandwidth benchmark (ATLAS-341).

Benchmarks effective GB/s bandwidth and peak RAM for IQ4_XS, IQ4_NL, and
IQ3_S dequantization vs FP16 baseline, emitting a validated JSON report.
"""

from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from atlas.quant.i_quants import (
    dequantize_iq3_s,
    dequantize_iq4_nl,
    dequantize_iq4_xs,
)


def _bench_one(
    name: str,
    raw_bytes: bytes,
    num_elements: int,
    fn: Callable[[bytes, int], np.ndarray],
    iters: int = 5,
) -> Dict[str, Any]:
    # Warmup
    _ = fn(raw_bytes, num_elements)

    tracemalloc.start()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn(raw_bytes, num_elements)
        assert out.shape == (num_elements,)
    elapsed_s = max(1e-9, time.perf_counter() - t0)
    _, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    fp16_equiv_bytes = num_elements * 2
    effective_gb_s = (fp16_equiv_bytes * iters / elapsed_s) / 1e9
    return {
        "format": name,
        "num_elements": num_elements,
        "packed_bytes": len(raw_bytes),
        "fp16_equiv_bytes": fp16_equiv_bytes,
        "compression_ratio": round(fp16_equiv_bytes / max(1, len(raw_bytes)), 3),
        "effective_gb_s": round(effective_gb_s, 4),
        "peak_ram_bytes": int(peak_ram_bytes),
    }


def run_benchmark(num_elements: int = 256 * 256) -> Dict[str, Any]:
    """Run I-Quant vs FP16 benchmark and return validated JSON report."""
    n_256 = num_elements // 256
    n_32 = num_elements // 32

    fp16_raw = np.ones(num_elements, dtype=np.float16).tobytes()
    iq4_xs_raw = bytes(n_256 * 136)
    iq4_nl_raw = bytes(n_32 * 18)
    iq3_s_raw = bytes(n_256 * 110)

    results: List[Dict[str, Any]] = [
        _bench_one("FP16", fp16_raw, num_elements, lambda b, n: np.frombuffer(b, dtype=np.float16).astype(np.float32)),
        _bench_one("IQ4_XS", iq4_xs_raw, num_elements, dequantize_iq4_xs),
        _bench_one("IQ4_NL", iq4_nl_raw, num_elements, dequantize_iq4_nl),
        _bench_one("IQ3_S", iq3_s_raw, num_elements, dequantize_iq3_s),
    ]
    return {
        "schema": "atlas.bench.iquants/v1",
        "num_elements": num_elements,
        "results": results,
    }


def main() -> int:
    report = run_benchmark()
    assert report["schema"] == "atlas.bench.iquants/v1"
    assert len(report["results"]) == 4
    for row in report["results"]:
        assert row["effective_gb_s"] > 0.0
        assert row["packed_bytes"] > 0
        assert row["peak_ram_bytes"] >= 0
    print(json.dumps(report, indent=2))
    print("ATLAS-341_BENCH_IQUANTS_PASS: benchmark completed and JSON schema validated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
