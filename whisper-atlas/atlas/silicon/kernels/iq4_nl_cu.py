"""Whisper ATLAS v2.0 Pure Silicon — IQ4_NL Non-Linear 16-Entry LUT Fused GEMV CUDA `.cu` Kernel.

GGUF IQ4_NL block layout (18 bytes per 32 weights):
  - bytes [0..2): fp16 `d`
  - bytes [2..18): 16 packed bytes; low nibble -> LUT[q0], high nibble -> LUT[q1]
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

IQ4_NL_BLOCK_SIZE = 32
IQ4_NL_BYTES_PER_BLOCK = 18

IQ4_NL_CU_SRC = r"""
__device__ __constant__ signed char KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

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

extern "C" __global__ void dequantize_iq4_nl_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 18;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    float* dst = out + b * 32;
    for (int j = 0; j < 16; ++j) {
        unsigned char p = blk[2 + j];
        dst[j] = d * (float)KVALUES_IQ4NL[p & 0x0Fu];
        dst[j + 16] = d * (float)KVALUES_IQ4NL[p >> 4];
    }
}

extern "C" __global__ void gemv_iq4_nl_f32(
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
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const float* x_blk = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            unsigned char p = blk[2 + j];
            bsum += (float)KVALUES_IQ4NL[p & 0x0Fu] * x_blk[j] + (float)KVALUES_IQ4NL[p >> 4] * x_blk[j + 16];
        }
        acc += d * bsum;
    }
    y[row] = acc;
}
"""


def dequantize_iq4_nl(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    raw_c = raw_blocks.contiguous()
    if not raw_c.is_cuda:
        raise RuntimeError("dequantize_iq4_nl requires CUDA device")
    out = torch.empty(num_blocks * IQ4_NL_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ4_NL_CU_SRC, "dequantize_iq4_nl_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_iq4_nl_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    if in_features % IQ4_NL_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 32")
    blocks_per_row = in_features // IQ4_NL_BLOCK_SIZE
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ4_NL_CU_SRC, "gemv_iq4_nl_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)],
    )
    return y
