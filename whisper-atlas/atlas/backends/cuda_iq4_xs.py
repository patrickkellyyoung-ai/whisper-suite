"""GPU-resident IQ4_XS LUT dequantization and linear projection on CUDA."""

from __future__ import annotations

import struct
import torch

QK_K = 256
IQ4_XS_BLOCK_BYTES = 136

KVALUES_IQ4NL = [
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113,
]


def _f16_bytes_to_f32(b0: int, b1: int) -> float:
    return float(struct.unpack("<e", bytes([b0, b1]))[0])


def dequantize_iq4_xs_cpu(w_bytes: bytes, rows: int, k: int) -> torch.Tensor:
    """CPU reference IQ4_XS dequantizer returning float32 tensor of shape (rows, k)."""
    if k % QK_K != 0:
        raise ValueError(f"k={k} must be a multiple of {QK_K}")
    nb = k // QK_K
    expected_len = rows * nb * IQ4_XS_BLOCK_BYTES
    if len(w_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} bytes, got {len(w_bytes)}")

    out = torch.empty((rows, k), dtype=torch.float32)
    for r in range(rows):
        for b in range(nb):
            off = (r * nb + b) * IQ4_XS_BLOCK_BYTES
            blk = w_bytes[off : off + IQ4_XS_BLOCK_BYTES]
            d = _f16_bytes_to_f32(blk[0], blk[1])
            scales_h = int.from_bytes(blk[2:4], "little")
            scales_l = blk[4:8]
            qs = blk[8:136]
            for ib in range(8):
                ls_low = (scales_l[ib // 2] >> (4 * (ib % 2))) & 0x0F
                ls_high = ((scales_h >> (2 * ib)) & 3) << 4
                dl = d * float((ls_low | ls_high) - 32)
                q_base = ib * 16
                out_base = b * QK_K + ib * 32
                for j in range(16):
                    byte = qs[q_base + j]
                    out[r, out_base + j] = dl * float(KVALUES_IQ4NL[byte & 0x0F])
                    out[r, out_base + 16 + j] = dl * float(KVALUES_IQ4NL[byte >> 4])
    return out


def cuda_iq4_xs_gemv(
    w_bytes: bytes,
    x: torch.Tensor,
    rows: int,
    k: int,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Execute GPU-resident IQ4_XS LUT dequantization and linear projection on CUDA."""
    if k % QK_K != 0:
        raise ValueError(f"k={k} must be a multiple of {QK_K}")
    nb = k // QK_K
    expected_len = rows * nb * IQ4_XS_BLOCK_BYTES
    if len(w_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} bytes, got {len(w_bytes)}")

    dev = torch.device(device)
    lut = torch.tensor(KVALUES_IQ4NL, dtype=torch.float32, device=dev)
    raw = torch.frombuffer(bytearray(w_bytes), dtype=torch.uint8).to(dev).view(rows, nb, IQ4_XS_BLOCK_BYTES)

    d_bytes = raw[:, :, 0:2].contiguous().view(torch.float16).to(torch.float32)  # (rows, nb, 1)
    sh_bytes = raw[:, :, 2:4].to(torch.int32)
    scales_h = sh_bytes[:, :, 0] | (sh_bytes[:, :, 1] << 8)  # (rows, nb)
    scales_l = raw[:, :, 4:8].to(torch.int32)  # (rows, nb, 4)

    ib_idx = torch.arange(8, device=dev, dtype=torch.int32)
    ls_low = (scales_l[:, :, ib_idx // 2] >> (4 * (ib_idx % 2))) & 0x0F
    ls_high = ((scales_h.unsqueeze(-1) >> (2 * ib_idx)) & 3) << 4
    dl = d_bytes * ((ls_low | ls_high) - 32).to(torch.float32)  # (rows, nb, 8)

    qs = raw[:, :, 8:136].view(rows, nb, 8, 16)
    low_nib = (qs & 0x0F).to(torch.long)
    high_nib = (qs >> 4).to(torch.long)

    w_low = lut[low_nib] * dl.unsqueeze(-1)
    w_high = lut[high_nib] * dl.unsqueeze(-1)
    w_deq = torch.cat([w_low, w_high], dim=-1).reshape(rows, k)

    x_dev = x.to(device=dev, dtype=torch.float32)
    return torch.matmul(w_deq, x_dev)
