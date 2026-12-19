"""Whisper ATLAS v2.0 Pure Silicon — Q3_K (256-elem superblock) Fused Dequant-GEMV CUDA `.cu` Kernel.

GGUF Q3_K superblock layout (110 bytes per 256 weights):
  - bytes [0..32): `hmask` (3rd bit)
  - bytes [32..96): `qs` (low 2 bits)
  - bytes [96..108): `scales` (12 bytes packed 6-bit scales)
  - bytes [108..110): fp16 `d`
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q3_K_BLOCK_SIZE = 256
Q3_K_BYTES_PER_BLOCK = 110

Q3_K_CU_SRC = r"""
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

extern "C" __global__ void dequantize_q3_k_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 110;
    const unsigned char* hmask = blk;
    const unsigned char* qs = blk + 32;
    const unsigned char* sc_raw = blk + 96;
    float d_all = fp16_to_f32((unsigned short)blk[108] | ((unsigned short)blk[109] << 8));
    float* y = out + b * 256;

    unsigned int aux[4];
    for (int i = 0; i < 3; ++i) {
        aux[i] = (unsigned int)sc_raw[i*4] | ((unsigned int)sc_raw[i*4+1] << 8) | ((unsigned int)sc_raw[i*4+2] << 16) | ((unsigned int)sc_raw[i*4+3] << 24);
    }
    unsigned int kmask1 = 0x03030303u;
    unsigned int kmask2 = 0x0f0f0f0fu;
    unsigned int tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const signed char* scales = (const signed char*)aux;

    int is = 0;
    unsigned char m = 1;
    for (int n = 0; n < 256; n += 128) {
        const unsigned char* q = qs + (n / 4);
        float* y_p = y + n;
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            float dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int qval = (int)((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                y_p[j * 32 + l] = dl * (float)qval;
            }
            dl = d_all * (float)(scales[is++] - 32);
            for (int l = 0; l < 16; ++l) {
                int qval = (int)((q[l + 16] >> shift) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
                y_p[j * 32 + 16 + l] = dl * (float)qval;
            }
            shift += 2;
            m <<= 1;
        }
    }
}

extern "C" __global__ void gemv_q3_k_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 110;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 110;
        const unsigned char* hmask = blk;
        const unsigned char* qs = blk + 32;
        const unsigned char* sc_raw = blk + 96;
        float d_all = fp16_to_f32((unsigned short)blk[108] | ((unsigned short)blk[109] << 8));
        const float* x_blk = x + b * 256;

        unsigned int aux[4];
        for (int i = 0; i < 3; ++i) {
            aux[i] = (unsigned int)sc_raw[i*4] | ((unsigned int)sc_raw[i*4+1] << 8) | ((unsigned int)sc_raw[i*4+2] << 16) | ((unsigned int)sc_raw[i*4+3] << 24);
        }
        unsigned int kmask1 = 0x03030303u;
        unsigned int kmask2 = 0x0f0f0f0fu;
        unsigned int tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const signed char* scales = (const signed char*)aux;

        int is = 0;
        unsigned char m = 1;
        for (int n = 0; n < 256; n += 128) {
            const unsigned char* q = qs + (n / 4);
            const float* x_p = x_blk + n;
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int qval = (int)((q[l] >> shift) & 3u) - ((hmask[l] & m) ? 0 : 4);
                    acc += dl * (float)qval * x_p[j * 32 + l];
                }
                dl = d_all * (float)(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    int qval = (int)((q[l + 16] >> shift) & 3u) - ((hmask[l + 16] & m) ? 0 : 4);
                    acc += dl * (float)qval * x_p[j * 32 + 16 + l];
                }
                shift += 2;
                m <<= 1;
            }
        }
    }
    out_y[row] = acc;
}
"""


def dequantize_q3_k(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    raw_c = raw_blocks.contiguous()
    if not raw_c.is_cuda:
        raise RuntimeError("dequantize_q3_k CPU fallback requires CUDA or use CUDA device")
    out = torch.empty(num_blocks * Q3_K_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q3_K_CU_SRC, "dequantize_q3_k_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q3_k_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    if in_features % Q3_K_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 256")
    blocks_per_row = in_features // Q3_K_BLOCK_SIZE
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q3_K_CU_SRC, "gemv_q3_k_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)],
    )
    return y
