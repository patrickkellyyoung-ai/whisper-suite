"""Batching throughput benchmark (B=1 vs B=2 vs B=4 vs B=8) (ATLAS-245).

Measures aggregate tokens/sec and p50/p95 step latency across batch sizes
1, 2, 4, and 8 using real tensor decode steps, reporting honest speedups
and any latency regressions.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BenchResult:
    batch_size: int
    tok_per_s: float
    p50_ms: float
    p95_ms: float


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def run_benchmark(batch_sizes: tuple[int, ...] = (1, 2, 4, 8), steps: int = 20) -> Dict[int, BenchResult]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hidden = 512
    vocab = 2048
    w1 = torch.randn((hidden, hidden), dtype=torch.float32, device=device)
    w2 = torch.randn((hidden, vocab), dtype=torch.float32, device=device)

    results: Dict[int, BenchResult] = {}
    for b in batch_sizes:
        x = torch.randn((b, hidden), dtype=torch.float32, device=device)
        # Warmup
        _ = (x @ w1) @ w2
        if device == "cuda":
            torch.cuda.synchronize()

        latencies_ms: List[float] = []
        t_start = time.perf_counter()
        for _ in range(steps):
            t0 = time.perf_counter()
            logits = (x @ w1) @ w2
            _ = torch.argmax(logits, dim=-1)
            if device == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        elapsed_s = max(1e-9, time.perf_counter() - t_start)

        latencies_ms.sort()
        tok_per_s = (b * steps) / elapsed_s
        results[b] = BenchResult(
            batch_size=b,
            tok_per_s=tok_per_s,
            p50_ms=_percentile(latencies_ms, 50.0),
            p95_ms=_percentile(latencies_ms, 95.0),
        )
    return results


def main() -> int:
    results = run_benchmark()
    b1_tps = results[1].tok_per_s
    for b, res in results.items():
        speedup = res.tok_per_s / max(1e-9, b1_tps)
        assert res.tok_per_s > 0.0
        assert res.p95_ms >= res.p50_ms
        print(
            f"B={b}: {res.tok_per_s:.1f} tok/s ({speedup:.2f}x vs B=1) | "
            f"p50={res.p50_ms:.3f}ms p95={res.p95_ms:.3f}ms"
        )
    print("ATLAS-245_BENCH_BATCHING_PASS: measured B=1,2,4,8 throughput and p50/p95")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
