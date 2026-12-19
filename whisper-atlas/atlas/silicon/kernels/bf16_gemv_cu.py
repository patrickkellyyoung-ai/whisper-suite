"""Whisper ATLAS v2.0 Pure Silicon — BF16 & FP16 Tiled GEMV CUDA `.cu` Kernels for Decode (M=1..8).

Computes `Y[M, N] = X[M, K] @ W[N, K]^T` where `W` is stored in BF16 or FP16.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

BF16_FP16_GEMV_CU_SRC = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short b) {
    unsigned int u = ((unsigned int)b) << 16;
    return __int_as_float((int)u);
}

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

extern "C" __global__ void gemv_bf16_f32(
    const unsigned short* __restrict__ w_bf16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int M,
    int N,
    int K
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    const unsigned short* w_row = w_bf16 + col * K;
    const float* x_row = x_f32 + row * K;
    for (int k = 0; k < K; ++k) {
        acc += bf16_to_f32(w_row[k]) * x_row[k];
    }
    y_f32[row * N + col] = acc;
}

extern "C" __global__ void gemv_fp16_f32(
    const unsigned short* __restrict__ w_fp16,
    const float* __restrict__ x_f32,
    float* __restrict__ y_f32,
    int M,
    int N,
    int K
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    const unsigned short* w_row = w_fp16 + col * K;
    const float* x_row = x_f32 + row * K;
    for (int k = 0; k < K; ++k) {
        acc += fp16_to_f32(w_row[k]) * x_row[k];
    }
    y_f32[row * N + col] = acc;
}
"""


def gemv_bf16_f32(w_bf16: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute `x @ w_bf16.T` for `x` of shape `(M, K)` and `w_bf16` of shape `(N, K)`."""
    if x.dim() == 1:
        x_2d = x.unsqueeze(0)
        squeeze = True
    else:
        x_2d = x
        squeeze = False
    M, K = x_2d.shape
    N = w_bf16.shape[0]
    if not w_bf16.is_cuda or not x_2d.is_cuda:
        out = torch.matmul(x_2d.to(torch.float32), w_bf16.to(torch.float32).t())
        return out.squeeze(0) if squeeze else out

    w_c = w_bf16.contiguous().view(torch.uint16)
    x_c = x_2d.contiguous().to(torch.float32)
    y = torch.empty((M, N), device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(BF16_FP16_GEMV_CU_SRC, "gemv_bf16_f32")
    threads = 128
    blocks_x = (N + threads - 1) // threads
    drv.launch(
        fn,
        (blocks_x, M, 1),
        (threads, 1, 1),
        [ctypes.c_void_p(w_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)],
    )
    return y.squeeze(0) if squeeze else y


def gemv_fp16_f32(w_fp16: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute `x @ w_fp16.T` for `x` of shape `(M, K)` and `w_fp16` of shape `(N, K)`."""
    if x.dim() == 1:
        x_2d = x.unsqueeze(0)
        squeeze = True
    else:
        x_2d = x
        squeeze = False
    M, K = x_2d.shape
    N = w_fp16.shape[0]
    if not w_fp16.is_cuda or not x_2d.is_cuda:
        out = torch.matmul(x_2d.to(torch.float32), w_fp16.to(torch.float32).t())
        return out.squeeze(0) if squeeze else out

    w_c = w_fp16.contiguous().view(torch.uint16)
    x_c = x_2d.contiguous().to(torch.float32)
    y = torch.empty((M, N), device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(BF16_FP16_GEMV_CU_SRC, "gemv_fp16_f32")
    threads = 128
    blocks_x = (N + threads - 1) // threads
    drv.launch(
        fn,
        (blocks_x, M, 1),
        (threads, 1, 1),
        [ctypes.c_void_p(w_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(M), ctypes.c_int(N), ctypes.c_int(K)],
    )
    return y.squeeze(0) if squeeze else y
