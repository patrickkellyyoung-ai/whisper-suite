"""ATLAS-347: CUDA Q3_K and Q2_K on-the-fly dequant & GEMV."""

from __future__ import annotations

import torch

QK_K = 256
Q2_K_BLOCK_BYTES = 84
Q3_K_BLOCK_BYTES = 110


def dequantize_q2_k_cuda(w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """Dequantize GPU-resident Q2_K blocks `[n_rows, (k/256)*84]` to `float32 [n_rows, k]`."""
    assert w_bytes.is_cuda, "w_bytes must be on CUDA"
    assert k % QK_K == 0
    nb = k // QK_K
    blocks = w_bytes.view(n_rows * nb, Q2_K_BLOCK_BYTES)

    scales = blocks[:, 0:16]  # [B, 16]
    qs = blocks[:, 16:80]     # [B, 64]
    d = blocks[:, 80:82].contiguous().view(torch.float16).to(torch.float32)     # [B, 1]
    dmin = blocks[:, 82:84].contiguous().view(torch.float16).to(torch.float32)  # [B, 1]

    out = torch.empty((n_rows * nb, QK_K), device=w_bytes.device, dtype=torch.float32)
    y_idx = 0
    is_idx = 0
    for n in range(2):
        q_off = n * 32
        for j in range(4):
            shift = j * 2
            sc0 = scales[:, is_idx : is_idx + 1]
            dl0 = d * (sc0 & 0x0F).to(torch.float32)
            ml0 = dmin * (sc0 >> 4).to(torch.float32)
            q0 = ((qs[:, q_off : q_off + 16] >> shift) & 3).to(torch.float32)
            out[:, y_idx : y_idx + 16] = dl0 * q0 - ml0
            y_idx += 16
            is_idx += 1

            sc1 = scales[:, is_idx : is_idx + 1]
            dl1 = d * (sc1 & 0x0F).to(torch.float32)
            ml1 = dmin * (sc1 >> 4).to(torch.float32)
            q1 = ((qs[:, q_off + 16 : q_off + 32] >> shift) & 3).to(torch.float32)
            out[:, y_idx : y_idx + 16] = dl1 * q1 - ml1
            y_idx += 16
            is_idx += 1

    return out.view(n_rows, k)


def linear_q2_k_cuda(x: torch.Tensor, w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """On-the-fly Q2_K dequantization + linear projection `x @ W^T` on CUDA."""
    w_f32 = dequantize_q2_k_cuda(w_bytes, n_rows, k)
    return torch.matmul(x, w_f32.t())


def dequantize_q3_k_cuda(w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """Dequantize GPU-resident Q3_K blocks `[n_rows, (k/256)*110]` to `float32 [n_rows, k]`."""
    assert w_bytes.is_cuda, "w_bytes must be on CUDA"
    assert k % QK_K == 0
    nb = k // QK_K
    blocks = w_bytes.view(n_rows * nb, Q3_K_BLOCK_BYTES)

    hmask = blocks[:, 0:32]
    qs = blocks[:, 32:96]
    sc_raw = blocks[:, 96:108]
    d_all = blocks[:, 108:110].contiguous().view(torch.float16).to(torch.float32)

    # Decode 12-byte packed 6-bit scales -> 16 signed scales
    s0 = (sc_raw[:, 0:4].to(torch.int32) & 0x0F) | (((sc_raw[:, 8:12].to(torch.int32) >> 0) & 0x03) << 4)
    s1 = (sc_raw[:, 4:8].to(torch.int32) & 0x0F) | (((sc_raw[:, 8:12].to(torch.int32) >> 2) & 0x03) << 4)
    s2 = ((sc_raw[:, 0:4].to(torch.int32) >> 4) & 0x0F) | (((sc_raw[:, 8:12].to(torch.int32) >> 4) & 0x03) << 4)
    s3 = ((sc_raw[:, 4:8].to(torch.int32) >> 4) & 0x0F) | (((sc_raw[:, 8:12].to(torch.int32) >> 6) & 0x03) << 4)
    scales = (torch.cat([s0, s1, s2, s3], dim=1) - 32).to(torch.float32)

    out = torch.empty((n_rows * nb, QK_K), device=w_bytes.device, dtype=torch.float32)
    y_idx = 0
    is_idx = 0
    m = 1
    for n in range(2):
        q_off = n * 32
        for j in range(4):
            shift = j * 2
            dl0 = d_all * scales[:, is_idx : is_idx + 1]
            q2_0 = ((qs[:, q_off : q_off + 16] >> shift) & 3).to(torch.float32)
            h0 = torch.where((hmask[:, 0:16] & m) != 0, 0.0, 4.0)
            out[:, y_idx : y_idx + 16] = dl0 * (q2_0 - h0)
            y_idx += 16
            is_idx += 1

            dl1 = d_all * scales[:, is_idx : is_idx + 1]
            q2_1 = ((qs[:, q_off + 16 : q_off + 32] >> shift) & 3).to(torch.float32)
            h1 = torch.where((hmask[:, 16:32] & m) != 0, 0.0, 4.0)
            out[:, y_idx : y_idx + 16] = dl1 * (q2_1 - h1)
            y_idx += 16
            is_idx += 1
            m <<= 1

    return out.view(n_rows, k)


def linear_q3_k_cuda(x: torch.Tensor, w_bytes: torch.Tensor, n_rows: int, k: int) -> torch.Tensor:
    """On-the-fly Q3_K dequantization + linear projection `x @ W^T` on CUDA."""
    w_f32 = dequantize_q3_k_cuda(w_bytes, n_rows, k)
    return torch.matmul(x, w_f32.t())
