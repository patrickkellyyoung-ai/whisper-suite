"""Whisper ATLAS v2.0 Pure Silicon — Elementwise Fused Add-Residual & Scale CUDA `.cu` Kernels.

Compiles and launches native CUDA C++ kernels via `atlas.silicon.nvrtc_driver.get_driver()`
with zero llama.cpp dependency.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

RESIDUAL_CU_SRC = r"""
extern "C" __global__ void fused_add_residual_f32(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    float* __restrict__ out,
    float scale,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] + scale * residual[idx];
    }
}

extern "C" __global__ void fused_scale_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    float scale,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = x[idx] * scale;
    }
}
"""


def fused_add_residual(x: torch.Tensor, residual: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Compute `x + scale * residual` using NVRTC CUDA kernel on CUDA tensors."""
    if x.shape != residual.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {residual.shape}")
    if not x.is_cuda:
        return x + scale * residual

    x_c = x.contiguous().to(torch.float32)
    r_c = residual.contiguous().to(torch.float32)
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out.to(x.dtype)

    drv = get_driver()
    fn = drv.get_function(RESIDUAL_CU_SRC, "fused_add_residual_f32")

    threads = 256
    blocks = (n + threads - 1) // threads
    p_x = ctypes.c_void_p(x_c.data_ptr())
    p_r = ctypes.c_void_p(r_c.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_scale = ctypes.c_float(float(scale))
    c_n = ctypes.c_int(n)

    drv.launch(fn, (blocks, 1, 1), (threads, 1, 1), [p_x, p_r, p_o, c_scale, c_n])
    return out.to(x.dtype)


def fused_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Compute `x * scale` using NVRTC CUDA kernel on CUDA tensors."""
    if not x.is_cuda:
        return x * scale

    x_c = x.contiguous().to(torch.float32)
    out = torch.empty_like(x_c)
    n = x_c.numel()
    if n == 0:
        return out.to(x.dtype)

    drv = get_driver()
    fn = drv.get_function(RESIDUAL_CU_SRC, "fused_scale_f32")

    threads = 256
    blocks = (n + threads - 1) // threads
    p_x = ctypes.c_void_p(x_c.data_ptr())
    p_o = ctypes.c_void_p(out.data_ptr())
    c_scale = ctypes.c_float(float(scale))
    c_n = ctypes.c_int(n)

    drv.launch(fn, (blocks, 1, 1), (threads, 1, 1), [p_x, p_o, c_scale, c_n])
    return out.to(x.dtype)
