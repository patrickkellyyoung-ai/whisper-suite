"""Reusable NVRTC float32 shuffle/block reductions and a real row reducer.

The header supports one-dimensional blocks of 1..1024 threads. Warp functions
require all lanes in a contiguous active prefix to call with the same mask;
only lane zero receives the complete reduction. Block functions require every
thread to participate and return the result to every thread. Sum propagates NaN;
max uses fmaxf semantics (ignores NaNs, yielding -infinity for all-NaN input).
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.nvrtc_driver import get_driver


WARP_OPS_CUH = r"""
#ifndef ATLAS_SILICON_WARP_OPS_CUH
#define ATLAS_SILICON_WARP_OPS_CUH
namespace atlas_silicon {
template<bool Maximum>
__device__ __forceinline__ float identity() {
    return Maximum ? __int_as_float(0xff800000) : 0.0f;
}
template<bool Maximum>
__device__ __forceinline__ float combine(float a, float b) {
    return Maximum ? fmaxf(a, b) : a + b;
}
template<bool Maximum>
__device__ __forceinline__ float warp_reduce(float value, unsigned mask) {
    const int lane = threadIdx.x & 31;
    const int count = __popc(mask);
    for (int delta = 16; delta > 0; delta >>= 1) {
        float other = __shfl_down_sync(mask, value, delta);
        if (lane + delta < count) value = combine<Maximum>(value, other);
    }
    return value;
}
__device__ __forceinline__ float warp_sum(float value, unsigned mask) {
    return warp_reduce<false>(value, mask);
}
__device__ __forceinline__ float warp_max(float value, unsigned mask) {
    return warp_reduce<true>(combine<true>(identity<true>(), value), mask);
}
template<bool Maximum>
__device__ __forceinline__ float block_reduce(float value) {
    __shared__ float partial[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = combine<Maximum>(identity<Maximum>(), value);
    value = warp_reduce<Maximum>(value, __activemask());
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    if (warp == 0) {
        const int count = (blockDim.x + 31) / 32;
        float total = lane < count ? partial[lane] : identity<Maximum>();
        total = warp_reduce<Maximum>(total, __activemask());
        if (lane == 0) partial[0] = total;
    }
    __syncthreads();
    float result = partial[0];
    // Protect shared scratch from reuse by a faster warp on the next call.
    __syncthreads();
    return result;
}
__device__ __forceinline__ float block_sum(float value) {
    return block_reduce<false>(value);
}
__device__ __forceinline__ float block_max(float value) {
    return block_reduce<true>(value);
}
}
#endif
"""

REDUCTION_CU = WARP_OPS_CUH + r"""
template<bool Maximum>
__device__ void reduce_row(const float* x, float* out, int columns) {
    float value = atlas_silicon::identity<Maximum>();
    const unsigned long long base = (unsigned long long)blockIdx.x * columns;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x)
        value = atlas_silicon::combine<Maximum>(value, x[base + col]);
    value = atlas_silicon::block_reduce<Maximum>(value);
    if (threadIdx.x == 0) out[blockIdx.x] = value;
}
extern "C" __global__ void atlas_row_sum(const float* x, float* out, int columns) {
    reduce_row<false>(x, out, columns);
}
extern "C" __global__ void atlas_row_max(const float* x, float* out, int columns) {
    reduce_row<true>(x, out, columns);
}
"""


def reduce_rows(values: torch.Tensor, *, operation: str = "sum", block_size: int = 256) -> torch.Tensor:
    """Reduce contiguous CUDA float32 rows on the caller's current CUDA stream."""
    if operation not in ("sum", "max"):
        raise ValueError("operation must be 'sum' or 'max'")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= 1024:
        raise ValueError("block_size must be an integer in 1..1024")
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a torch.Tensor")
    if values.device.type != "cuda" or values.dtype != torch.float32:
        raise ValueError("values must be a CUDA float32 tensor")
    if values.ndim != 2 or not values.is_contiguous():
        raise ValueError("values must be a contiguous two-dimensional tensor")
    rows, columns = values.shape
    if not 1 <= columns <= 2**31 - 1 or rows > 2**31 - 1:
        raise ValueError("columns must be in 1..INT_MAX and rows must not exceed INT_MAX")
    with torch.cuda.device(values.device):
        result = torch.empty(rows, dtype=values.dtype, device=values.device)
        if rows == 0:
            return result
        driver = get_driver()
        function = driver.get_function(REDUCTION_CU, "atlas_row_" + operation,
                                       device_idx=values.device.index)
        stream = torch.cuda.current_stream(values.device)
        driver.launch(function, (rows, 1, 1), (block_size, 1, 1),
                      [values, result, ctypes.c_int32(columns)], stream_ptr=stream.cuda_stream)
        values.record_stream(stream)
        return result


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_010_warp_ops.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_010_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
