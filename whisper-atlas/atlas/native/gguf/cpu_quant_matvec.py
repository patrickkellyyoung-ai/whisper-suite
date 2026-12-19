"""CPU NumPy fallback quantized Q4_K / Q6_K / Q8_0 MatVec for Whisper ATLAS v3.0."""
from __future__ import annotations

import numpy as np

Q8_0_BLOCK_SIZE = 32
Q8_0_BYTES = 34  # 2 (f16 scale) + 32 (i8)

QK_K = 256
Q4_K_BYTES = 144  # 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)
Q6_K_BYTES = 210  # 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)


def dequantize_q8_0(raw: bytes, num_elements: int) -> np.ndarray:
    """Dequantize Q8_0 raw bytes into float32 array of length num_elements."""
    if num_elements % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(f"Q8_0 num_elements ({num_elements}) must be a multiple of {Q8_0_BLOCK_SIZE}")
    n_blocks = num_elements // Q8_0_BLOCK_SIZE
    expected = n_blocks * Q8_0_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q8_0 buffer too small: {len(raw)} < {expected}")

    arr = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(n_blocks, Q8_0_BYTES)
    scales = arr[:, :2].view(np.float16).astype(np.float32)  # (n_blocks, 1)
    quants = arr[:, 2:].view(np.int8).astype(np.float32)     # (n_blocks, 32)
    return (scales * quants).reshape(num_elements)


def dequantize_q4_k(raw: bytes, num_elements: int) -> np.ndarray:
    """Dequantize Q4_K raw bytes into float32 array of length num_elements."""
    if num_elements % QK_K != 0:
        raise ValueError(f"Q4_K num_elements ({num_elements}) must be a multiple of {QK_K}")
    n_blocks = num_elements // QK_K
    expected = n_blocks * Q4_K_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q4_K buffer too small: {len(raw)} < {expected}")

    arr = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(n_blocks, Q4_K_BYTES)
    d = arr[:, 0:2].view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    dmin = arr[:, 2:4].view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    scales_raw = arr[:, 4:16]   # (n_blocks, 12)
    qs = arr[:, 16:144]         # (n_blocks, 128)

    out = np.empty((n_blocks, QK_K), dtype=np.float32)
    # 8 sub-blocks of 32 elements each; unpack 6-bit scale & min per sub-block
    for j in range(4):
        sc0 = (scales_raw[:, j] & 0x3F).astype(np.float32)[:, None]
        m0 = (scales_raw[:, j + 4] & 0x3F).astype(np.float32)[:, None]
        sc1 = ((scales_raw[:, j + 8] & 0x0F) | ((scales_raw[:, j] >> 6) << 4)).astype(np.float32)[:, None]
        m1 = ((scales_raw[:, j + 8] >> 4) | ((scales_raw[:, j + 4] >> 6) << 4)).astype(np.float32)[:, None]

        q_slice = qs[:, j * 32 : (j + 1) * 32]
        out[:, j * 64 : j * 64 + 32] = d * sc0 * (q_slice & 0x0F).astype(np.float32) - dmin * m0
        out[:, j * 64 + 32 : (j + 1) * 64] = d * sc1 * (q_slice >> 4).astype(np.float32) - dmin * m1

    return out.reshape(num_elements)


def dequantize_q6_k(raw: bytes, num_elements: int) -> np.ndarray:
    """Dequantize Q6_K raw bytes into float32 array of length num_elements."""
    if num_elements % QK_K != 0:
        raise ValueError(f"Q6_K num_elements ({num_elements}) must be a multiple of {QK_K}")
    n_blocks = num_elements // QK_K
    expected = n_blocks * Q6_K_BYTES
    if len(raw) < expected:
        raise ValueError(f"Q6_K buffer too small: {len(raw)} < {expected}")

    arr = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(n_blocks, Q6_K_BYTES)
    ql = arr[:, 0:128]
    qh = arr[:, 128:192]
    scales = arr[:, 192:208].view(np.int8).astype(np.float32)
    d = arr[:, 208:210].view(np.float16).astype(np.float32).reshape(n_blocks, 1)

    out = np.empty((n_blocks, QK_K), dtype=np.float32)
    for n in range(2):
        ql_n = ql[:, n * 64 : (n + 1) * 64]
        qh_n = qh[:, n * 32 : (n + 1) * 32]
        sc_base = n * 8
        for l_idx in range(32):
            is_idx = l_idx // 16
            q1 = ((ql_n[:, l_idx] & 0x0F) | (((qh_n[:, l_idx] >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_n[:, l_idx + 32] & 0x0F) | (((qh_n[:, l_idx] >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_n[:, l_idx] >> 4) | (((qh_n[:, l_idx] >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_n[:, l_idx + 32] >> 4) | (((qh_n[:, l_idx] >> 6) & 3) << 4)).astype(np.int32) - 32

            out[:, n * 128 + l_idx] = d[:, 0] * scales[:, sc_base + is_idx] * q1
            out[:, n * 128 + l_idx + 32] = d[:, 0] * scales[:, sc_base + is_idx + 2] * q2
            out[:, n * 128 + l_idx + 64] = d[:, 0] * scales[:, sc_base + is_idx + 4] * q3
            out[:, n * 128 + l_idx + 96] = d[:, 0] * scales[:, sc_base + is_idx + 6] * q4

    return out.reshape(num_elements)


def quant_matvec(
    weight_bytes: bytes,
    x: np.ndarray,
    out_features: int,
    in_features: int,
    qtype: str = "Q8_0",
) -> np.ndarray:
    """Compute y = W @ x where W is quantized in Q8_0, Q4_K, or Q6_K."""
    x_vec = np.asarray(x, dtype=np.float32).reshape(in_features)
    total = out_features * in_features
    qt = qtype.upper()

    if qt == "Q8_0":
        w = dequantize_q8_0(weight_bytes, total)
    elif qt == "Q4_K":
        w = dequantize_q4_k(weight_bytes, total)
    elif qt == "Q6_K":
        w = dequantize_q6_k(weight_bytes, total)
    else:
        raise ValueError(f"Unsupported qtype: {qtype!r}")

    return w.reshape(out_features, in_features) @ x_vec
