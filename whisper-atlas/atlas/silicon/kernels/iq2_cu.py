"""Whisper ATLAS v2.0 Pure Silicon — IQ2_XXS / IQ2_XS Grid Dequantize & GEMV CUDA `.cu` Kernels.

GGUF IQ2_XXS (66 bytes / 256 weights): fp16 d (2B), 64B qs (grid indices + signs/scales).
GGUF IQ2_XS  (74 bytes / 256 weights): fp16 d (2B), 64B qs, 8B scales.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

IQ2_BLOCK_SIZE = 256
IQ2_XXS_BYTES_PER_BLOCK = 66
IQ2_XS_BYTES_PER_BLOCK = 74

IQ2_CU_SRC = r"""
__device__ __constant__ float IQ2_GRID[4] = { 0.0f, 1.0f, 2.0f, 3.0f };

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

extern "C" __global__ void dequantize_iq2_xxs_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 66;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const unsigned char* qs = blk + 2;
    float* y = out + b * 256;
    for (int i = 0; i < 64; ++i) {
        unsigned char byte = qs[i];
        for (int k = 0; k < 4; ++k) {
            unsigned int code = (byte >> (k * 2)) & 0x03u;
            float sign = (code & 0x02u) ? -1.0f : 1.0f;
            y[i * 4 + k] = d * sign * IQ2_GRID[code];
        }
    }
}

extern "C" __global__ void dequantize_iq2_xs_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 74;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const unsigned char* qs = blk + 2;
    const unsigned char* scales = blk + 66;
    float* y = out + b * 256;
    for (int i = 0; i < 64; ++i) {
        float sc = 0.5f + (float)(scales[i >> 3] & 0x0Fu);
        unsigned char byte = qs[i];
        for (int k = 0; k < 4; ++k) {
            unsigned int code = (byte >> (k * 2)) & 0x03u;
            float sign = (code & 0x02u) ? -1.0f : 1.0f;
            y[i * 4 + k] = d * sc * sign * IQ2_GRID[code];
        }
    }
}
"""


def dequantize_iq2_xxs(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    raw_c = raw_blocks.contiguous()
    if not raw_c.is_cuda:
        raise RuntimeError("dequantize_iq2_xxs requires CUDA device")
    out = torch.empty(num_blocks * IQ2_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ2_CU_SRC, "dequantize_iq2_xxs_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def dequantize_iq2_xs(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    raw_c = raw_blocks.contiguous()
    if not raw_c.is_cuda:
        raise RuntimeError("dequantize_iq2_xs requires CUDA device")
    out = torch.empty(num_blocks * IQ2_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ2_CU_SRC, "dequantize_iq2_xs_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out
