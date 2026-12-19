"""Whisper ATLAS v2.0 Pure Silicon — Q4_0 Dequantize & Fused Q4_0xF32 GEMV CUDA `.cu` Kernels.

GGUF Q4_0 block layout (18 bytes per 32 weights):
  - bytes [0..2): float16 scale `d` (stored as uint16)
  - bytes [2..18): 16 packed bytes; byte j holds low nibble -> weight[j] - 8, high nibble -> weight[j + 16] - 8
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q4_0_BLOCK_SIZE = 32
Q4_0_BYTES_PER_BLOCK = 18

Q4_0_CU_SRC = r"""
__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp = (h & 0x7C00u) >> 10;
    unsigned int mant = (h & 0x03FFu);
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return __int_as_float((int)f);
}

extern "C" __global__ void dequantize_q4_0_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 18;
    unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
    float d = fp16_to_f32(d_bits);
    float* dst = out + b * 32;
    for (int j = 0; j < 16; ++j) {
        unsigned char packed = blk[2 + j];
        int q0 = (int)(packed & 0x0Fu) - 8;
        int q1 = (int)(packed >> 4) - 8;
        dst[j] = d * (float)q0;
        dst[j + 16] = d * (float)q1;
    }
}

extern "C" __global__ void gemv_q4_0_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 18;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 18;
        unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        float d = fp16_to_f32(d_bits);
        const float* x_blk = x + b * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            unsigned char packed = blk[2 + j];
            int q0 = (int)(packed & 0x0Fu) - 8;
            int q1 = (int)(packed >> 4) - 8;
            block_sum += (float)q0 * x_blk[j] + (float)q1 * x_blk[j + 16];
        }
        acc += d * block_sum;
    }
    y[row] = acc;
}
"""


def dequantize_q4_0(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """Dequantize `num_blocks` Q4_0 blocks into a float32 tensor of shape `(num_blocks * 32,)`."""
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, Q4_0_BYTES_PER_BLOCK)[:num_blocks]
        d = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)
        packed = u8[:, 2:]
        lo = (packed & 0x0F).to(torch.int32) - 8
        hi = (packed >> 4).to(torch.int32) - 8
        qs = torch.cat([lo, hi], dim=1).to(torch.float32)
        return (d * qs).reshape(-1)

    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * Q4_0_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_0_CU_SRC, "dequantize_q4_0_f32")
    threads = 128
    blocks = (num_blocks + threads - 1) // threads
    drv.launch(
        fn,
        (blocks, 1, 1),
        (threads, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)],
    )
    return out


def gemv_q4_0_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    """Fused Q4_0 x F32 GEMV: `y = W_q4 @ x`."""
    if in_features % Q4_0_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 32")
    blocks_per_row = in_features // Q4_0_BLOCK_SIZE

    if not raw_weights.is_cuda or not x.is_cuda:
        w_f32 = dequantize_q4_0(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w_f32, x.cpu().to(torch.float32)).to(x.device)

    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_0_CU_SRC, "gemv_q4_0_f32")
    threads = 128
    blocks = (out_features + threads - 1) // threads
    drv.launch(
        fn,
        (blocks, 1, 1),
        (threads, 1, 1),
        [
            ctypes.c_void_p(raw_c.data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int(out_features),
            ctypes.c_int(blocks_per_row),
        ],
    )
    return y
