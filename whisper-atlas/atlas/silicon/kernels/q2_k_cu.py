"""Whisper ATLAS v2.0 Pure Silicon — Q2_K (256-elem superblock) Fused Dequant-GEMV CUDA `.cu` Kernel.

GGUF Q2_K superblock layout (84 bytes per 256 weights):
  - bytes [0..16): `scales` (low 4 bits = scale, high 4 bits = min)
  - bytes [16..80): `qs` (2 bits per weight)
  - bytes [80..82): fp16 `d`
  - bytes [82..84): fp16 `dmin`
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q2_K_BLOCK_SIZE = 256
Q2_K_BYTES_PER_BLOCK = 84

Q2_K_CU_SRC = r"""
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

extern "C" __global__ void dequantize_q2_k_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 84;
    const unsigned char* scales = blk;
    const unsigned char* qs = blk + 16;
    float d = fp16_to_f32((unsigned short)blk[80] | ((unsigned short)blk[81] << 8));
    float dmin = fp16_to_f32((unsigned short)blk[82] | ((unsigned short)blk[83] << 8));
    float* y = out + b * 256;

    int is = 0;
    for (int n = 0; n < 256; n += 128) {
        const unsigned char* q = qs + (n / 4);
        float* y_p = y + n;
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            unsigned char sc = scales[is++];
            float dl = d * (float)(sc & 0x0Fu);
            float ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                y_p[j * 32 + l] = dl * (float)((q[l] >> shift) & 3u) - ml;
            }
            sc = scales[is++];
            dl = d * (float)(sc & 0x0Fu);
            ml = dmin * (float)(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                y_p[j * 32 + 16 + l] = dl * (float)((q[l + 16] >> shift) & 3u) - ml;
            }
            shift += 2;
        }
    }
}

extern "C" __global__ void gemv_q2_k_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 84;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 84;
        const unsigned char* scales = blk;
        const unsigned char* qs = blk + 16;
        float d = fp16_to_f32((unsigned short)blk[80] | ((unsigned short)blk[81] << 8));
        float dmin = fp16_to_f32((unsigned short)blk[82] | ((unsigned short)blk[83] << 8));
        const float* x_blk = x + b * 256;

        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            const unsigned char* q = qs + (n / 4);
            const float* x_p = x_blk + n;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                unsigned char sc = scales[is++];
                float dl = d * (float)(sc & 0x0Fu);
                float ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    acc += (dl * (float)((q[l] >> shift) & 3u) - ml) * x_p[j * 32 + l];
                }
                sc = scales[is++];
                dl = d * (float)(sc & 0x0Fu);
                ml = dmin * (float)(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    acc += (dl * (float)((q[l + 16] >> shift) & 3u) - ml) * x_p[j * 32 + 16 + l];
                }
                shift += 2;
            }
        }
    }
    out_y[row] = acc;
}
"""


def dequantize_q2_k(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    raw_c = raw_blocks.contiguous()
    if not raw_c.is_cuda:
        raise RuntimeError("dequantize_q2_k requires CUDA device")
    out = torch.empty(num_blocks * Q2_K_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q2_K_CU_SRC, "dequantize_q2_k_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q2_k_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    if in_features % Q2_K_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 256")
    blocks_per_row = in_features // Q2_K_BLOCK_SIZE
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q2_K_CU_SRC, "gemv_q2_k_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)],
    )
    return y
