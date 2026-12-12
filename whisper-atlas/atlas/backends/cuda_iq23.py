"""GPU-resident IQ2/IQ3 codebook dequantization and linear projection on CUDA."""

from __future__ import annotations

import struct
import torch

QK_K = 256
IQ3_S_BLOCK_BYTES = 110
IQ2_S_BLOCK_BYTES = 82


def _f16_bytes_to_f32(b0: int, b1: int) -> float:
    return float(struct.unpack("<e", bytes([b0, b1]))[0])


def dequantize_iq3_s_cpu(w_bytes: bytes, rows: int, k: int) -> torch.Tensor:
    """CPU reference IQ3_S dequantizer returning float32 tensor of shape (rows, k)."""
    nb = k // QK_K
    out = torch.empty((rows, k), dtype=torch.float32)
    for r in range(rows):
        for b in range(nb):
            off = (r * nb + b) * IQ3_S_BLOCK_BYTES
            blk = w_bytes[off : off + IQ3_S_BLOCK_BYTES]
            d = _f16_bytes_to_f32(blk[0], blk[1])
            qs = blk[2:66]
            qh = blk[66:74]
            signs = blk[74:106]
            scales = blk[106:110]
            for ib32 in range(8):
                sc4 = (scales[ib32 // 2] >> (4 * (ib32 % 2))) & 0x0F
                db = d * (1.0 + 2.0 * float(sc4))
                qh_byte = qh[ib32]
                for l in range(4):
                    idx0 = qs[ib32 * 8 + l * 2] | (((qh_byte >> (l * 2)) & 1) << 8)
                    idx1 = qs[ib32 * 8 + l * 2 + 1] | (((qh_byte >> (l * 2 + 1)) & 1) << 8)
                    sb = signs[ib32 * 4 + l]
                    for j in range(4):
                        g0 = float(((idx0 >> (j * 2)) & 3) * 2 + 1)
                        g1 = float(((idx1 >> (j * 2)) & 3) * 2 + 1)
                        s0 = -1.0 if (sb & (1 << j)) else 1.0
                        s1 = -1.0 if (sb & (1 << (j + 4))) else 1.0
                        out[r, b * QK_K + ib32 * 32 + l * 8 + j] = db * g0 * s0
                        out[r, b * QK_K + ib32 * 32 + l * 8 + 4 + j] = db * g1 * s1
    return out


def cuda_iq3_s_gemv(
    w_bytes: bytes,
    x: torch.Tensor,
    rows: int,
    k: int,
    device: str = "cuda:0",
) -> torch.Tensor:
    """Execute GPU-resident IQ3_S codebook dequantization and linear projection on CUDA."""
    dev = torch.device(device)
    nb = k // QK_K
    raw = torch.frombuffer(bytearray(w_bytes), dtype=torch.uint8).to(dev).view(rows, nb, IQ3_S_BLOCK_BYTES)

    d = raw[:, :, 0:2].contiguous().view(torch.float16).to(torch.float32)  # (rows, nb, 1)
    scales = raw[:, :, 106:110].to(torch.int32)
    ib_idx = torch.arange(8, device=dev, dtype=torch.int32)
    sc4 = (scales[:, :, ib_idx // 2] >> (4 * (ib_idx % 2))) & 0x0F
    db = d * (1.0 + 2.0 * sc4.to(torch.float32))  # (rows, nb, 8)

    qs = raw[:, :, 2:66].view(rows, nb, 8, 8).to(torch.int32)  # (rows, nb, 8, 8)
    signs = raw[:, :, 74:106].view(rows, nb, 8, 4).to(torch.int32)

    j_idx = torch.arange(4, device=dev, dtype=torch.int32)
    # Reshape qs into pairs (4, 2)
    qs_pair = qs.view(rows, nb, 8, 4, 2)
    g0 = ((qs_pair[:, :, :, :, 0].unsqueeze(-1) >> (2 * j_idx)) & 3) * 2 + 1
    g1 = ((qs_pair[:, :, :, :, 1].unsqueeze(-1) >> (2 * j_idx)) & 3) * 2 + 1

    s0 = torch.where(((signs.unsqueeze(-1) >> j_idx) & 1) != 0, -1.0, 1.0)
    s1 = torch.where(((signs.unsqueeze(-1) >> (j_idx + 4)) & 1) != 0, -1.0, 1.0)

    w_pair = torch.cat([g0.to(torch.float32) * s0, g1.to(torch.float32) * s1], dim=-1)  # (rows, nb, 8, 4, 8)
    w_deq = (w_pair.view(rows, nb, 8, 32) * db.unsqueeze(-1)).reshape(rows, k)

    return torch.matmul(w_deq, x.to(device=dev, dtype=torch.float32))
