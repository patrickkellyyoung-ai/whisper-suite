"""ATLAS-359: CUDA quantized kernel throughput & VRAM benchmark on RTX 3050."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_iq4_nl import IQ4_NL_BLOCK_BYTES, QK_IQ4_NL, linear_iq4_nl_cuda
from atlas.backends.cuda_q23_k import Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, linear_q2_k_cuda, linear_q3_k_cuda


def run_benchmark(n_rows: int = 2048, k: int = 2048, iters: int = 10) -> Dict[str, Dict[str, float]]:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    x = torch.randn((1, k), device=dev, dtype=torch.float32)

    # FP16 baseline
    w_fp16 = torch.randn((n_rows, k), device=dev, dtype=torch.float16)
    fp16_bytes = w_fp16.numel() * w_fp16.element_size()
    x_fp16 = x.to(torch.float16)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start_ev.record()
    for _ in range(iters):
        _ = torch.matmul(x_fp16, w_fp16.t())
    end_ev.record()
    torch.cuda.synchronize()
    fp16_ms = start_ev.elapsed_time(end_ev) / iters

    results: Dict[str, Dict[str, float]] = {
        "FP16": {"ms": fp16_ms, "vram_bytes": float(fp16_bytes), "vram_reduction": 1.0}
    }

    configs = [
        ("IQ4_NL", (k // QK_IQ4_NL) * IQ4_NL_BLOCK_BYTES, linear_iq4_nl_cuda),
        ("Q3_K", (k // 256) * Q3_K_BLOCK_BYTES, linear_q3_k_cuda),
        ("Q2_K", (k // 256) * Q2_K_BLOCK_BYTES, linear_q2_k_cuda),
    ]
    for name, row_b, fn in configs:
        w_q = torch.zeros((n_rows, row_b), device=dev, dtype=torch.uint8)
        q_bytes = w_q.numel() * w_q.element_size()
        torch.cuda.synchronize()
        start_ev.record()
        for _ in range(iters):
            _ = fn(x, w_q, n_rows, k)
        end_ev.record()
        torch.cuda.synchronize()
        ms = start_ev.elapsed_time(end_ev) / iters
        results[name] = {
            "ms": ms,
            "vram_bytes": float(q_bytes),
            "vram_reduction": fp16_bytes / q_bytes,
        }

    return results


if __name__ == "__main__":
    res = run_benchmark()
    for k, v in res.items():
        print(f"{k}: {v['ms']:.3f} ms, {v['vram_bytes']/1024:.1f} KB, {v['vram_reduction']:.2f}x VRAM reduction")
