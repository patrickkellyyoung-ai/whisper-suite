"""CUDA/NVRTC Warp-Shuffle Q6_K MatVec Kernel (ATLAS3-020-R2).
Implements Q6_K (256-element super-block, 210 bytes/block) warp-shuffle
matrix-vector multiplication for Whisper ATLAS v3.0 native GGUF inference.
"""
import struct
from typing import List, Sequence

QK_K = 256
Q6K_BLOCK_BYTES = 210  # 128 (ql) + 64 (qh) + 16 (scales) + 2 (d fp16)

Q6K_MATVEC_CUDA_SOURCE = r"""
#include <cuda_fp16.h>
#include <stdint.h>

extern "C" __global__ void q6k_matvec_kernel(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int cols
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    int lane = threadIdx.x & 31;
    int num_blocks = cols / 256;
    const uint8_t* row_ptr = weights + (size_t)row * num_blocks * 210;

    float acc = 0.0f;
    for (int b = 0; b < num_blocks; ++b) {
        const uint8_t* blk = row_ptr + b * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* scales = (const int8_t*)(blk + 192);
        half d_h = *reinterpret_cast<const half*>(blk + 208);
        float d = __half2float(d_h);

        for (int idx = lane; idx < 256; idx += 32) {
            int n = idx >> 7;
            int l = idx & 127;
            int is = idx >> 4;
            uint8_t ql_byte = ql[l];
            uint8_t qh_byte = qh[l & 63];
            int q_low = (n == 0) ? (ql_byte & 0x0F) : (ql_byte >> 4);
            int q_high = ((qh_byte >> (2 * (idx >> 5))) & 0x03) << 4;
            int q = (q_low | q_high) - 32;
            float w = d * (float)scales[is] * (float)q;
            acc += w * x[b * 256 + idx];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFF, acc, offset);
    }
    if (lane == 0) {
        y[row] = acc;
    }
}
"""


def dequantize_q6k_block(block_bytes: bytes) -> List[float]:
    if len(block_bytes) != Q6K_BLOCK_BYTES:
        raise ValueError(f"Expected {Q6K_BLOCK_BYTES} bytes, got {len(block_bytes)}")

    ql = block_bytes[:128]
    qh = block_bytes[128:192]
    scales = struct.unpack("<16b", block_bytes[192:208])
    (d,) = struct.unpack("<e", block_bytes[208:210])

    out = [0.0] * QK_K
    for idx in range(QK_K):
        n = idx >> 7
        l = idx & 127
        is_idx = idx >> 4
        q_low = (ql[l] & 0x0F) if n == 0 else (ql[l] >> 4)
        q_high = ((qh[l & 63] >> (2 * (idx >> 5))) & 0x03) << 4
        q = (q_low | q_high) - 32
        out[idx] = float(d) * float(scales[is_idx]) * float(q)
    return out


def q6k_matvec_reference(weights_bytes: bytes, x: Sequence[float], rows: int, cols: int) -> List[float]:
    if cols % QK_K != 0:
        raise ValueError("cols must be a multiple of 256")
    blocks_per_row = cols // QK_K
    expected_bytes = rows * blocks_per_row * Q6K_BLOCK_BYTES
    if len(weights_bytes) != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} weight bytes, got {len(weights_bytes)}")

    y = [0.0] * rows
    for r in range(rows):
        acc = 0.0
        row_off = r * blocks_per_row * Q6K_BLOCK_BYTES
        for b in range(blocks_per_row):
            blk = weights_bytes[row_off + b * Q6K_BLOCK_BYTES : row_off + (b + 1) * Q6K_BLOCK_BYTES]
            vals = dequantize_q6k_block(blk)
            x_base = b * QK_K
            for i in range(QK_K):
                acc += vals[i] * float(x[x_base + i])
        y[r] = acc
    return y
