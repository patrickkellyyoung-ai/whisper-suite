"""Whisper ATLAS v2.0 Pure Silicon — Fused Gate+Up Dual-Projection Quantized MLP Kernel.

Computes `silu(W_gate @ x) * (W_up @ x)` for Q8_0 quantized weights in one NVRTC CUDA kernel.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

FUSED_GATE_UP_CU_SRC = r"""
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

extern "C" __global__ void fused_gate_up_q8_0_f32(
    const unsigned char* __restrict__ w_gate,
    const unsigned char* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    int row_bytes = blocks_per_row * 34;
    float g = q8_0_row_dot(w_gate + row * row_bytes, x, blocks_per_row);
    float u = q8_0_row_dot(w_up + row * row_bytes, x, blocks_per_row);
    float silu_g = g / (1.0f + expf(-g));
    out[row] = silu_g * u;
}
"""


def fused_gate_up_q8_0(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    x: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Compute `silu(W_gate @ x) * (W_up @ x)` in one fused NVRTC CUDA kernel."""
    if in_features % 32 != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 32")
    blocks_per_row = in_features // 32
    x_c = x.contiguous().to(torch.float32)
    out = torch.empty(out_features, device=x_c.device, dtype=torch.float32)

    drv = get_driver()
    fn = drv.get_function(FUSED_GATE_UP_CU_SRC, "fused_gate_up_q8_0_f32")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_void_p(w_gate.contiguous().data_ptr()),
            ctypes.c_void_p(w_up.contiguous().data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int(out_features),
            ctypes.c_int(blocks_per_row),
        ],
    )
    return out
