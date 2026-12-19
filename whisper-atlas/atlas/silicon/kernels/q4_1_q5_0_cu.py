"""Whisper ATLAS v2.0 Pure Silicon — Q4_1 & Q5_0 Dequantize + Fused GEMV CUDA `.cu` Kernels.

GGUF Q4_1 (20 bytes / 32 weights): fp16 d (2B), fp16 m (2B), 16B nibbles -> d*q + m.
GGUF Q5_0 (22 bytes / 32 weights): fp16 d (2B), uint32 qh (4B), 16B nibbles -> d*(q5 - 16).
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q4_1_BYTES_PER_BLOCK = 20
Q5_0_BYTES_PER_BLOCK = 22
BLOCK_SIZE = 32

Q4_1_Q5_0_CU_SRC = r"""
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

extern "C" __global__ void dequantize_q4_1_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 20;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    float m = fp16_to_f32((unsigned short)blk[2] | ((unsigned short)blk[3] << 8));
    float* dst = out + b * 32;
    for (int j = 0; j < 16; ++j) {
        unsigned char p = blk[4 + j];
        dst[j] = d * (float)(p & 0x0Fu) + m;
        dst[j + 16] = d * (float)(p >> 4) + m;
    }
}

extern "C" __global__ void gemv_q4_1_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 20;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 20;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        float m = fp16_to_f32((unsigned short)blk[2] | ((unsigned short)blk[3] << 8));
        const float* x_blk = x + b * 32;
        for (int j = 0; j < 16; ++j) {
            unsigned char p = blk[4 + j];
            acc += (d * (float)(p & 0x0Fu) + m) * x_blk[j];
            acc += (d * (float)(p >> 4) + m) * x_blk[j + 16];
        }
    }
    y[row] = acc;
}

extern "C" __global__ void dequantize_q5_0_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 22;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8) | ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
    float* dst = out + b * 32;
    for (int j = 0; j < 16; ++j) {
        unsigned char p = blk[6 + j];
        int h0 = ((qh >> j) & 1u) << 4;
        int h1 = ((qh >> (j + 16)) & 1u) << 4;
        int q0 = ((int)(p & 0x0Fu) | h0) - 16;
        int q1 = ((int)(p >> 4) | h1) - 16;
        dst[j] = d * (float)q0;
        dst[j + 16] = d * (float)q1;
    }
}

extern "C" __global__ void gemv_q5_0_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 22;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 22;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8) | ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
        const float* x_blk = x + b * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            unsigned char p = blk[6 + j];
            int h0 = ((qh >> j) & 1u) << 4;
            int h1 = ((qh >> (j + 16)) & 1u) << 4;
            int q0 = ((int)(p & 0x0Fu) | h0) - 16;
            int q1 = ((int)(p >> 4) | h1) - 16;
            bsum += (float)q0 * x_blk[j] + (float)q1 * x_blk[j + 16];
        }
        acc += d * bsum;
    }
    y[row] = acc;
}
"""


def dequantize_q4_1(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, Q4_1_BYTES_PER_BLOCK)[:num_blocks]
        d = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)
        m = u8[:, 2:4].contiguous().view(torch.float16).to(torch.float32)
        p = u8[:, 4:]
        qs = torch.cat([(p & 0x0F).to(torch.float32), (p >> 4).to(torch.float32)], dim=1)
        return (d * qs + m).reshape(-1)
    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_1_Q5_0_CU_SRC, "dequantize_q4_1_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q4_1_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    blocks_per_row = in_features // BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_q4_1(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_1_Q5_0_CU_SRC, "gemv_q4_1_f32")
    drv.launch(fn, ((out_features + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)])
    return y


def dequantize_q5_0(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, Q5_0_BYTES_PER_BLOCK)[:num_blocks]
        d = u8[:, :2].contiguous().view(torch.float16).to(torch.float32)
        qh = u8[:, 2:6].contiguous().view(torch.int32)
        p = u8[:, 6:]
        lo_bits = torch.stack([((qh[:, 0] >> j) & 1) << 4 for j in range(16)], dim=1)
        hi_bits = torch.stack([((qh[:, 0] >> (j + 16)) & 1) << 4 for j in range(16)], dim=1)
        q0 = ((p & 0x0F).to(torch.int32) | lo_bits) - 16
        q1 = ((p >> 4).to(torch.int32) | hi_bits) - 16
        return (d * torch.cat([q0, q1], dim=1).to(torch.float32)).reshape(-1)
    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_1_Q5_0_CU_SRC, "dequantize_q5_0_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q5_0_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    blocks_per_row = in_features // BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_q5_0(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q4_1_Q5_0_CU_SRC, "gemv_q5_0_f32")
    drv.launch(fn, ((out_features + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)])
    return y
