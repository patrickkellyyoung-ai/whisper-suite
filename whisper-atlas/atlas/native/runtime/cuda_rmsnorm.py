"""Fused residual-add + RMSNorm CUDA kernel (ATLAS3-042).

For each row of ``x`` (shape ``(rows, n)``) the kernel computes, in one pass
over memory:

    r      = x + residual              (written to r_out, the new residual stream)
    y      = r * rsqrt(mean(r^2) + eps) * weight

One CUDA block handles one row. Its threads stride over the row, accumulate
sum-of-squares in shared memory, reduce it with a tree, and apply the scale.
The kernel is compiled at runtime with NVRTC and launched through the
project's shared ``CudaDriverBridge`` (``atlas/silicon/nvrtc_driver.py``). No
nvcc, no PyCUDA. Device memory is torch CUDA tensors.

``rmsnorm_residual_reference`` is the float64 host oracle used by the tests.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]   # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BLOCK_THREADS = 256

KERNEL_SRC = r"""
extern "C" __global__ void rmsnorm_residual(const float* __restrict__ x,
                                            const float* __restrict__ residual,
                                            const float* __restrict__ weight,
                                            float* __restrict__ y,
                                            float* __restrict__ r_out,
                                            int n,
                                            float eps) {
    __shared__ float red[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const long long base = (long long)row * n;

    float acc = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = x[base + i] + residual[base + i];
        r_out[base + i] = v;
        acc += v * v;
    }
    red[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)n + eps);
    for (int i = tid; i < n; i += blockDim.x) {
        y[base + i] = r_out[base + i] * inv * weight[i];
    }
}
"""


class RMSNormError(ValueError):
    """Raised for shape or device problems before a launch."""


def rmsnorm_residual_reference(x: np.ndarray, residual: np.ndarray, weight: np.ndarray,
                               eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Float64 oracle returning (y, r_out) with the same semantics as the kernel."""
    xv = np.asarray(x, dtype=np.float64)
    rv = np.asarray(residual, dtype=np.float64)
    wv = np.asarray(weight, dtype=np.float64)
    r = xv + rv
    ms = (r * r).mean(axis=-1, keepdims=True)
    y = r / np.sqrt(ms + eps) * wv
    return y, r


def _validate(x: Any, residual: Any, weight: Any) -> tuple[int, int]:
    import torch  # noqa: PLC0415

    if x.dim() != 2:
        raise RMSNormError("x must be 2-D (rows, n)")
    if residual.shape != x.shape:
        raise RMSNormError("residual must match x in shape")
    if weight.dim() != 1 or weight.shape[0] != x.shape[1]:
        raise RMSNormError("weight must be 1-D with length n")
    for t, name in ((x, "x"), (residual, "residual"), (weight, "weight")):
        if t.dtype != torch.float32:
            raise RMSNormError(f"{name} must be float32")
        if not t.is_cuda:
            raise RMSNormError(f"{name} must be on a CUDA device")
        if not t.is_contiguous():
            raise RMSNormError(f"{name} must be contiguous")
    rows, n = x.shape
    if n < 1 or rows < 1:
        raise RMSNormError("rows and n must be positive")
    return rows, n


def rmsnorm_residual_cuda(x: Any, residual: Any, weight: Any, eps: float = 1e-6,
                          device_idx: int | None = None) -> tuple[Any, Any]:
    """Run the fused kernel on CUDA tensors. Returns (y, r_out) as new CUDA tensors."""
    import torch  # noqa: PLC0415
    from atlas.silicon.nvrtc_driver import get_driver  # noqa: PLC0415

    rows, n = _validate(x, residual, weight)
    if device_idx is None:
        device_idx = x.device.index or 0
    driver = get_driver()
    func = driver.get_function(KERNEL_SRC, "rmsnorm_residual", device_idx=device_idx)
    y = torch.empty_like(x)
    r_out = torch.empty_like(x)
    driver.launch(
        func,
        grid=(rows, 1, 1),
        block=(BLOCK_THREADS, 1, 1),
        args=[x, residual, weight, y, r_out, int(n), float(eps)],
    )
    torch.cuda.synchronize(device_idx)
    return y, r_out


def cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False
