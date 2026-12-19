"""Whisper ATLAS v2.0 Pure Silicon — Q6_K (256-elem superblock) Fused Dequant-GEMV CUDA `.cu` Kernel.

GGUF Q6_K superblock layout (210 bytes per 256 weights):
  - bytes [0..128): `ql` (low 4 bits)
  - bytes [128..192): `qh` (high 2 bits)
  - bytes [192..208): `scales` (16 signed int8)
  - bytes [208..210): fp16 `d`
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q6_K_BLOCK_SIZE = 256
Q6_K_BYTES_PER_BLOCK = 210

Q6_K_CU_SRC = r"""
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

extern "C" __global__ void dequantize_q6_k_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 210;
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* sc = (const signed char*)(blk + 192);
    float d = fp16_to_f32((unsigned short)blk[208] | ((unsigned short)blk[209] << 8));
    float* y = out + b * 256;

    for (int n = 0; n < 256; n += 128) {
        const unsigned char* ql_p = ql + (n / 2);
        const unsigned char* qh_p = qh + (n / 4);
        const signed char* sc_p = sc + (n / 16);
        float* y_p = y + n;
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int q1 = (int)((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4)) - 32;
            int q2 = (int)((ql_p[l + 32] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4)) - 32;
            int q3 = (int)((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4)) - 32;
            int q4 = (int)((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3u) << 4)) - 32;
            y_p[l + 0] = d * (float)sc_p[is + 0] * (float)q1;
            y_p[l + 32] = d * (float)sc_p[is + 2] * (float)q2;
            y_p[l + 64] = d * (float)sc_p[is + 4] * (float)q3;
            y_p[l + 96] = d * (float)sc_p[is + 6] * (float)q4;
        }
    }
}

extern "C" __global__ void gemv_q6_k_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 210;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 210;
        const unsigned char* ql = blk;
        const unsigned char* qh = blk + 128;
        const signed char* sc = (const signed char*)(blk + 192);
        float d = fp16_to_f32((unsigned short)blk[208] | ((unsigned short)blk[209] << 8));
        const float* x_blk = x + b * 256;
        for (int n = 0; n < 256; n += 128) {
            const unsigned char* ql_p = ql + (n / 2);
            const unsigned char* qh_p = qh + (n / 4);
            const signed char* sc_p = sc + (n / 16);
            const float* x_p = x_blk + n;
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql_p[l] & 0x0Fu) | (((qh_p[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql_p[l + 32] & 0x0Fu) | (((qh_p[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3u) << 4)) - 32;
                acc += d * (float)sc_p[is + 0] * (float)q1 * x_p[l + 0];
                acc += d * (float)sc_p[is + 2] * (float)q2 * x_p[l + 32];
                acc += d * (float)sc_p[is + 4] * (float)q3 * x_p[l + 64];
                acc += d * (float)sc_p[is + 6] * (float)q4 * x_p[l + 96];
            }
        }
    }
    out_y[row] = acc;
}
"""


def dequantize_q6_k(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, Q6_K_BYTES_PER_BLOCK)[:num_blocks].cpu()
        out = torch.empty(num_blocks, Q6_K_BLOCK_SIZE, dtype=torch.float32)
        for b in range(num_blocks):
            blk = u8[b]
            ql = blk[:128].to(torch.int32)
            qh = blk[128:192].to(torch.int32)
            sc = blk[192:208].view(torch.int8).to(torch.float32)
            d = blk[208:210].view(torch.float16).to(torch.float32).item()
            for n in range(0, 256, 128):
                ql_p = ql[n // 2 : n // 2 + 64]
                qh_p = qh[n // 4 : n // 4 + 32]
                sc_p = sc[n // 16 : n // 16 + 8]
                for l in range(32):
                    is_idx = l // 16
                    q1 = ((ql_p[l] & 0x0F) | (((qh_p[l] >> 0) & 3) << 4)) - 32
                    q2 = ((ql_p[l + 32] & 0x0F) | (((qh_p[l] >> 2) & 3) << 4)) - 32
                    q3 = ((ql_p[l] >> 4) | (((qh_p[l] >> 4) & 3) << 4)) - 32
                    q4 = ((ql_p[l + 32] >> 4) | (((qh_p[l] >> 6) & 3) << 4)) - 32
                    out[b, n + l + 0] = d * sc_p[is_idx + 0] * q1
                    out[b, n + l + 32] = d * sc_p[is_idx + 2] * q2
                    out[b, n + l + 64] = d * sc_p[is_idx + 4] * q3
                    out[b, n + l + 96] = d * sc_p[is_idx + 6] * q4
        return out.reshape(-1)

    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * Q6_K_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q6_K_CU_SRC, "dequantize_q6_k_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q6_k_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    if in_features % Q6_K_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 256")
    blocks_per_row = in_features // Q6_K_BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_q6_k(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)

    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q6_K_CU_SRC, "gemv_q6_k_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)],
    )
    return y
