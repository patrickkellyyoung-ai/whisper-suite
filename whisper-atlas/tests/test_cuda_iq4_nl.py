"""ATLAS-349: Test CUDA IQ4_NL on-the-fly dequant & GEMV on cuda:0."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_iq4_nl import (
    IQ4_NL_BLOCK_BYTES,
    KVALUES_IQ4NL,
    QK_IQ4_NL,
    dequantize_iq4_nl_cuda,
    linear_iq4_nl_cuda,
)


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    x = torch.randn((2, QK_IQ4_NL), device=dev, dtype=torch.float32)

    w = torch.zeros((4, IQ4_NL_BLOCK_BYTES), device=dev, dtype=torch.uint8)
    w[:, 0:2] = torch.tensor([0x00, 0x38], device=dev, dtype=torch.uint8)  # 0.5
    for j in range(16):
        w[:, 2 + j] = (j & 0x0F) | (((15 - j) & 0x0F) << 4)

    y = linear_iq4_nl_cuda(x, w, 4, QK_IQ4_NL)
    assert y.shape == (2, 4) and torch.isfinite(y).all()

    # CPU reference
    w_cpu = w.cpu()
    ref_w = torch.zeros((4, QK_IQ4_NL), dtype=torch.float32)
    for r in range(4):
        for j in range(16):
            b = int(w_cpu[r, 2 + j].item())
            ref_w[r, j] = KVALUES_IQ4NL[b & 0x0F] * 0.5
            ref_w[r, j + 16] = KVALUES_IQ4NL[b >> 4] * 0.5
    ref_y = torch.matmul(x.cpu(), ref_w.t())
    max_diff = float((y.cpu() - ref_y).abs().max().item())
    assert max_diff < 1e-3, f"max_diff={max_diff} >= 1e-3"

    print(f"ATLAS-349 PASS: CUDA IQ4_NL dequant & GEMV matched CPU reference (max_diff={max_diff:.2e}) on cuda:0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
