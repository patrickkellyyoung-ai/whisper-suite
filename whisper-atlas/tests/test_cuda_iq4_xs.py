"""Tests for ATLAS-348 (atlas/backends/cuda_iq4_xs.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.backends.cuda_iq4_xs import (
    IQ4_XS_BLOCK_BYTES,
    cuda_iq4_xs_gemv,
    dequantize_iq4_xs_cpu,
)


def test_cuda_iq4_xs_matches_cpu() -> None:
    assert torch.cuda.is_available(), "CUDA device required for ATLAS-348"
    rows, k = 4, 256
    w = bytearray(rows * IQ4_XS_BLOCK_BYTES)
    for r in range(rows):
        off = r * IQ4_XS_BLOCK_BYTES
        w[off : off + 2] = b"\x00\x34"  # d = 0.25
        w[off + 2 : off + 4] = b"\x55\x55"
        for i in range(4):
            w[off + 4 + i] = ((i * 3 + r + 1) & 0xFF)
        for i in range(128):
            w[off + 8 + i] = ((i * 11 + r * 7) & 0xFF)

    x = torch.linspace(-1.0, 1.0, k, dtype=torch.float32)
    w_cpu = dequantize_iq4_xs_cpu(bytes(w), rows, k)
    expected = torch.matmul(w_cpu, x)
    got = cuda_iq4_xs_gemv(bytes(w), x, rows, k, device="cuda:0").cpu()

    rel_err = torch.max(torch.abs(got - expected) / torch.clamp(torch.abs(expected), min=1e-6)).item()
    assert rel_err < 1e-3, f"CUDA IQ4_XS GEMV rel_err={rel_err} exceeded 1e-3"


if __name__ == "__main__":
    test_cuda_iq4_xs_matches_cpu()
    print("ATLAS-348 PASS: CUDA IQ4_XS LUT dequant & GEMV matches CPU within 1e-3 on cuda:0")
