"""ATLAS-347: Test CUDA Q3_K and Q2_K on-the-fly dequant & GEMV on cuda:0."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.backends.cuda_q23_k import (
    Q2_K_BLOCK_BYTES,
    Q3_K_BLOCK_BYTES,
    QK_K,
    dequantize_q2_k_cuda,
    dequantize_q3_k_cuda,
    linear_q2_k_cuda,
    linear_q3_k_cuda,
)


def main() -> int:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    x = torch.randn((2, QK_K), device=dev, dtype=torch.float32)

    # Q2_K
    w2 = torch.zeros((3, Q2_K_BLOCK_BYTES), device=dev, dtype=torch.uint8)
    w2[:, 0:16] = 0x12
    w2[:, 16:80] = 0xAA
    w2[:, 80:82] = torch.tensor([0x00, 0x3C], device=dev, dtype=torch.uint8)  # 1.0
    w2[:, 82:84] = torch.tensor([0x00, 0x38], device=dev, dtype=torch.uint8)  # 0.5
    y2 = linear_q2_k_cuda(x, w2, 3, QK_K)
    assert y2.shape == (2, 3) and torch.isfinite(y2).all()
    ref2 = torch.matmul(x.cpu(), dequantize_q2_k_cuda(w2, 3, QK_K).cpu().t())
    assert float((y2.cpu() - ref2).abs().max().item()) < 2e-3

    # Q3_K
    w3 = torch.zeros((3, Q3_K_BLOCK_BYTES), device=dev, dtype=torch.uint8)
    w3[:, 0:32] = 0xFF
    w3[:, 32:96] = 0x55
    w3[:, 96:108] = 0x21
    w3[:, 108:110] = torch.tensor([0x00, 0x3C], device=dev, dtype=torch.uint8)
    y3 = linear_q3_k_cuda(x, w3, 3, QK_K)
    assert y3.shape == (2, 3) and torch.isfinite(y3).all()
    ref3 = torch.matmul(x.cpu(), dequantize_q3_k_cuda(w3, 3, QK_K).cpu().t())
    assert float((y3.cpu() - ref3).abs().max().item()) < 2e-3

    print("ATLAS-347 PASS: CUDA Q2_K and Q3_K dequant & GEMV matched CPU reference within 2e-3 on cuda:0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
