"""ATLAS-349: CUDA IQ4_NL on-the-fly dequant & GEMV kernel."""

from __future__ import annotations

import torch

QK_IQ4_NL = 32
IQ4_NL_BLOCK_BYTES = 18

KVALUES_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def dequantize_iq4_nl_cuda(w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """Dequantize GPU-resident IQ4_NL blocks `[n_rows, (k/32)*18]` to `float32 [n_rows, k]`."""
    assert w_bytes.is_cuda, "w_bytes must be on CUDA"
    assert k % QK_IQ4_NL == 0
    nb = k // QK_IQ4_NL
    blocks = w_bytes.view(n_rows * nb, IQ4_NL_BLOCK_BYTES)

    d = blocks[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [B, 1]
    qs = blocks[:, 2:18]  # [B, 16]

    lut = torch.tensor(KVALUES_IQ4NL, device=w_bytes.device, dtype=torch.float32)
    lo = lut[(qs & 0x0F).to(torch.long)]
    hi = lut[(qs >> 4).to(torch.long)]
    vals = torch.cat([lo, hi], dim=1) * d
    return vals.view(n_rows, k)


def linear_iq4_nl_cuda(x: torch.Tensor, w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """On-the-fly IQ4_NL LUT dequantization + linear projection `x @ W^T` on CUDA."""
    w_f32 = dequantize_iq4_nl_cuda(w_bytes, n_rows, k)
    return torch.matmul(x, w_f32.t())
