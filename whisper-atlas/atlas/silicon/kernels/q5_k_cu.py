"""Whisper ATLAS v2.0 Pure Silicon — Q5_K (256-elem superblock) Fused Dequant-GEMV CUDA `.cu` Kernel.

GGUF Q5_K superblock layout (176 bytes per 256 weights):
  - bytes [0..2): fp16 `d`
  - bytes [2..4): fp16 `dmin`
  - bytes [4..16): 12 bytes packed 6-bit scales & mins
  - bytes [16..48): 32 bytes `qh` (5th bit)
  - bytes [48..176): 128 bytes `qs` (4-bit nibbles)
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q5_K_BLOCK_SIZE = 256
Q5_K_BYTES_PER_BLOCK = 176

Q5_K_CU_SRC = r"""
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

__device__ __forceinline__ void get_scale_min_k4(int j, const unsigned char* q, unsigned char* d, unsigned char* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

extern "C" __global__ void dequantize_q5_k_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 176;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    float dmin = fp16_to_f32((unsigned short)blk[2] | ((unsigned short)blk[3] << 8));
    const unsigned char* scales = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;
    float* y = out + b * 256;

    int is = 0;
    unsigned char u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        unsigned char sc1, m1, sc2, m2;
        get_scale_min_k4(is + 0, scales, &sc1, &m1);
        get_scale_min_k4(is + 1, scales, &sc2, &m2);
        float d1 = d * (float)sc1;
        float min1 = dmin * (float)m1;
        float d2 = d * (float)sc2;
        float min2 = dmin * (float)m2;
        const unsigned char* q = qs + (j / 2);
        for (int l = 0; l < 32; ++l) {
            int q0 = (int)(q[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
            int q1 = (int)(q[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            y[j + l] = d1 * (float)q0 - min1;
            y[j + 32 + l] = d2 * (float)q1 - min2;
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

extern "C" __global__ void gemv_q5_k_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ out_y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 176;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 176;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        float dmin = fp16_to_f32((unsigned short)blk[2] | ((unsigned short)blk[3] << 8));
        const unsigned char* scales = blk + 4;
        const unsigned char* qh = blk + 16;
        const unsigned char* qs = blk + 48;
        const float* x_blk = x + b * 256;
        int is = 0;
        unsigned char u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, scales, &sc1, &m1);
            get_scale_min_k4(is + 1, scales, &sc2, &m2);
            float d1 = d * (float)sc1;
            float min1 = dmin * (float)m1;
            float d2 = d * (float)sc2;
            float min2 = dmin * (float)m2;
            const unsigned char* q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) {
                int q0 = (int)(q[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                int q1 = (int)(q[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                acc += (d1 * (float)q0 - min1) * x_blk[j + l];
                acc += (d2 * (float)q1 - min2) * x_blk[j + 32 + l];
            }
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    out_y[row] = acc;
}
"""


def dequantize_q5_k(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, Q5_K_BYTES_PER_BLOCK)[:num_blocks].cpu()
        out = torch.empty(num_blocks, Q5_K_BLOCK_SIZE, dtype=torch.float32)
        for b in range(num_blocks):
            blk = u8[b]
            d = blk[:2].view(torch.float16).to(torch.float32).item()
            dmin = blk[2:4].view(torch.float16).to(torch.float32).item()
            sc = blk[4:16].tolist()
            qh = blk[16:48]
            qs = blk[48:176]
            is_idx = 0
            u1, u2 = 1, 2
            for j in range(0, 256, 64):
                for sub in range(2):
                    jj = is_idx + sub
                    if jj < 4:
                        s_val = sc[jj] & 63
                        m_val = sc[jj + 4] & 63
                    else:
                        s_val = (sc[jj + 4] & 0x0F) | ((sc[jj - 4] >> 6) << 4)
                        m_val = (sc[jj + 4] >> 4) | ((sc[jj] >> 6) << 4)
                    q_slice = qs[j // 2 : j // 2 + 32]
                    nib = (q_slice & 0x0F) if sub == 0 else (q_slice >> 4)
                    mask = u1 if sub == 0 else u2
                    hi = ((qh & mask) != 0).to(torch.int32) * 16
                    out[b, j + sub * 32 : j + (sub + 1) * 32] = d * s_val * (nib.to(torch.int32) + hi).to(torch.float32) - dmin * m_val
                is_idx += 2
                u1 <<= 2
                u2 <<= 2
        return out.reshape(-1)

    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * Q5_K_BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q5_K_CU_SRC, "dequantize_q5_k_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_q5_k_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    if in_features % Q5_K_BLOCK_SIZE != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 256")
    blocks_per_row = in_features // Q5_K_BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_q5_k(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)

    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(Q5_K_CU_SRC, "gemv_q5_k_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)],
    )
    return y
