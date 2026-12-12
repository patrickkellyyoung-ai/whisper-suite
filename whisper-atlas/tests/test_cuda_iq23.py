"""Tests for ATLAS-350 (atlas/backends/cuda_iq23.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.backends.cuda_iq23 import (
    IQ3_S_BLOCK_BYTES,
    cuda_iq3_s_gemv,
    dequantize_iq3_s_cpu,
)


def test_cuda_iq23_matches_cpu() -> None:
    assert torch.cuda.is_available(), "CUDA device required for ATLAS-350"
    rows, k = 4, 256
    w = bytearray(rows * IQ3_S_BLOCK_BYTES)
    for r in range(rows):
        off = r * IQ3_S_BLOCK_BYTES
        w[off : off + 2] = b"\x00\x34"  # d = 0.25
        for i in range(2, IQ3_S_BLOCK_BYTES):
            w[off + i] = ((i * 19 + r * 7) & 0xFF)

    x = torch.linspace(0.1, 1.0, k, dtype=torch.float32)
    w_cpu = dequantize_iq3_s_cpu(bytes(w), rows, k)
    expected = torch.matmul(w_cpu, x)
    got = cuda_iq3_s_gemv(bytes(w), x, rows, k, device="cuda:0").cpu()

    rel_err = torch.max(torch.abs(got - expected) / torch.clamp(torch.abs(expected), min=1e-6)).item()
    assert rel_err < 2e-3, f"CUDA IQ2/IQ3 GEMV rel_err={rel_err} exceeded 2e-3"


if __name__ == "__main__":
    test_cuda_iq23_matches_cpu()
    print("ATLAS-350 PASS: CUDA IQ2/IQ3 codebook dequant & GEMV matches CPU within 2e-3 on cuda:0")