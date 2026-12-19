"""Whisper ATLAS v2.0 Pure Silicon — Fused QKV Triple-Projection Quantized Linear Kernel.

Computes Q, K, V projections from a single input vector `x` in one fused NVRTC CUDA kernel.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

FUSED_QKV_CU_SRC = r"""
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

__device__ __forceinline__ float q8_0_row_dot(const unsigned char* row_ptr, const float* x, int blocks_per_row) {
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 34;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const float* x_blk = x + b * 32;
        float bsum = 0.0f;
        for (int i = 0; i < 32; ++i) {
            bsum += (float)((signed char)blk[2 + i]) * x_blk[i];
        }
        acc += d * bsum;
    }
    return acc;
}

extern "C" __global__ void fused_qkv_q8_0_f32(
    const unsigned char* __restrict__ w_q,
    const unsigned char* __restrict__ w_k,
    const unsigned char* __restrict__ w_v,
    const float* __restrict__ x,
    float* __restrict__ out_q,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int dim_q,
    int dim_kv,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int row_bytes = blocks_per_row * 34;
    if (row < dim_q) {
        out_q[row] = q8_0_row_dot(w_q + row * row_bytes, x, blocks_per_row);
    }
    if (row < dim_kv) {
        out_k[row] = q8_0_row_dot(w_k + row * row_bytes, x, blocks_per_row);
        out_v[row] = q8_0_row_dot(w_v + row * row_bytes, x, blocks_per_row);
    }
}
"""


def fused_qkv_q8_0(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    x: torch.Tensor,
    dim_q: int,
    dim_kv: int,
    in_features: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute fused Q, K, V projections from Q8_0 weights in one kernel launch."""
    if in_features % 32 != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 32")
    blocks_per_row = in_features // 32
    x_c = x.contiguous().to(torch.float32)
    out_q = torch.empty(dim_q, device=x_c.device, dtype=torch.float32)
    out_k = torch.empty(dim_kv, device=x_c.device, dtype=torch.float32)
    out_v = torch.empty(dim_kv, device=x_c.device, dtype=torch.float32)

    drv = get_driver()
    fn = drv.get_function(FUSED_QKV_CU_SRC, "fused_qkv_q8_0_f32")
    max_dim = max(dim_q, dim_kv)
    drv.launch(
        fn,
        ((max_dim + 127) // 128, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_void_p(w_q.contiguous().data_ptr()),
            ctypes.c_void_p(w_k.contiguous().data_ptr()),
            ctypes.c_void_p(w_v.contiguous().data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(out_q.data_ptr()),
            ctypes.c_void_p(out_k.data_ptr()),
            ctypes.c_void_p(out_v.data_ptr()),
            ctypes.c_int(dim_q),
            ctypes.c_int(dim_kv),
            ctypes.c_int(blocks_per_row),
        ],
    )
    return out_q, out_k, out_v
