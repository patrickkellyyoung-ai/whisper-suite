"""ATLAS-352: Test chunked tile dequant-GEMM peak scratch VRAM < 64MB and exact parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_iq4_nl import IQ4_NL_BLOCK_BYTES, QK_IQ4_NL, linear_iq4_nl_cuda
from atlas.backends.cuda_tiled_quant import MAX_SCRATCH_BYTES, tiled_linear_iq4_nl_cuda


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")

    n_rows = 64
    k = QK_IQ4_NL * 4  # 128
    x = torch.randn((8, k), device=dev, dtype=torch.float32)
    w = torch.zeros((n_rows, (k // QK_IQ4_NL) * IQ4_NL_BLOCK_BYTES), device=dev, dtype=torch.uint8)
    w[:, 0::IQ4_NL_BLOCK_BYTES] = 0x00
    w[:, 1::IQ4_NL_BLOCK_BYTES] = 0x38
    w[:, 2::IQ4_NL_BLOCK_BYTES] = 0x5A

    ref = linear_iq4_nl_cuda(x, w, n_rows, k)

    torch.cuda.reset_peak_memory_stats(dev)
    base_mem = torch.cuda.memory_allocated(dev)
    out, tile_rows = tiled_linear_iq4_nl_cuda(x, w, n_rows, k, max_scratch_bytes=16 * 1024)
    peak_scratch = torch.cuda.max_memory_allocated(dev) - base_mem

    assert tile_rows < n_rows, f"Expected tiling, got tile_rows={tile_rows}"
    assert peak_scratch < MAX_SCRATCH_BYTES, f"Peak scratch {peak_scratch} >= 64MB"
    max_diff = float((out - ref).abs().max().item())
    assert max_diff < 1e-5, f"Parity diff {max_diff} >= 1e-5"

    print(
        f"ATLAS-352 PASS: Tiled dequant-GEMM (tile_rows={tile_rows}, "
        f"peak_scratch={peak_scratch}B < 64MB, max_diff={max_diff:.2e}) verified on cuda:0."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
