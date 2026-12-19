"""Whisper ATLAS v2.0 Pure Silicon — `__dp4a` Int8 Warp-Dot-Product Q8_0 x Q8_1 Kernel.

Uses hardware `dp4a.s32.s32` 4-way int8 dot product on sm_86 for fast Q8_0 x Q8_1 GEMV.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

DP4A_Q8_CU_SRC = r"""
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

__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

extern "C" __global__ void gemv_dp4a_q8_0_q8_1(
    const unsigned char* __restrict__ w_q8_0,
    const unsigned char* __restrict__ x_q8_1,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* w_row = w_q8_0 + row * blocks_per_row * 34;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* wb = w_row + b * 34;
        const unsigned char* xb = x_q8_1 + b * 36;
        float dw = fp16_to_f32((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float dx = fp16_to_f32((unsigned short)xb[0] | ((unsigned short)xb[1] << 8));
        int idot = 0;
        for (int k = 0; k < 32; k += 4) {
            int va = (int)wb[2 + k] | ((int)wb[3 + k] << 8) | ((int)wb[4 + k] << 16) | ((int)wb[5 + k] << 24);
            int vb = (int)xb[4 + k] | ((int)xb[5 + k] << 8) | ((int)xb[6 + k] << 16) | ((int)xb[7 + k] << 24);
            idot = dp4a_s32(va, vb, idot);
        }
        acc += dw * dx * (float)idot;
    }
    y[row] = acc;
}
"""


def gemv_dp4a_q8_0_q8_1(
    w_q8_0: torch.Tensor,
    x_q8_1: torch.Tensor,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    """Fused Q8_0 x Q8_1 GEMV using hardware `dp4a.s32.s32`."""
    if in_features % 32 != 0:
        raise ValueError(f"in_features ({in_features}) must be a multiple of 32")
    blocks_per_row = in_features // 32
    w_c = w_q8_0.contiguous()
    x_c = x_q8_1.contiguous()
    y = torch.empty(out_features, device=w_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(DP4A_Q8_CU_SRC, "gemv_dp4a_q8_0_q8_1")
    drv.launch(
        fn,
        ((out_features + 127) // 128, 1, 1),
        (128, 1, 1),
        [
            ctypes.c_void_p(w_c.data_ptr()),
            ctypes.c_void_p(x_c.data_ptr()),
            ctypes.c_void_p(y.data_ptr()),
            ctypes.c_int(out_features),
            ctypes.c_int(blocks_per_row),
        ],
    )
    return y
