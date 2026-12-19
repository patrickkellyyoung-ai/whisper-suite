"""Fused, overflow-resistant CUDA RMSNorm with optional Gemma weight offset."""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.kernels.swiglu_cu import _HELPERS as _STORAGE_CUH
from atlas.silicon.kernels.warp_ops import WARP_OPS_CUH
from atlas.silicon.nvrtc_driver import get_driver


_RMS_BODY = r"""
__device__ __forceinline__ float atlas_rms_ratio(float value, float scale) {
    float result;
    // The bridge enables fast math; reciprocal multiplication can overflow or
    // flush for extreme finite scales, so retain IEEE division explicitly.
    asm("div.rn.f32 %0, %1, %2;" : "=f"(result) : "f"(value), "f"(scale));
    return result;
}
template<int Type, int Weight>
__device__ void atlas_rms(const void* values, const void* weight, void* out,
                         int columns, float eps, float offset) {
    const unsigned long long base = (unsigned long long)blockIdx.x * columns;
    float largest = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x)
        largest = fmaxf(largest, fabsf(atlas_gated::load<Type>(values, base + col)));
    largest = atlas_silicon::block_max(largest);
    // Scale before squaring: neither huge nor subnormal finite inputs overflow.
    const float scale = fmaxf(largest, sqrtf(eps));
    float squares = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float v = atlas_rms_ratio(atlas_gated::load<Type>(values, base + col), scale);
        squares += v * v;
    }
    squares = atlas_silicon::block_sum(squares);
    const float inverse = rsqrtf(squares / columns + (eps / scale) / scale);
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float normalized = atlas_rms_ratio(atlas_gated::load<Type>(values, base + col), scale) * inverse;
        float gamma = atlas_gated::load<Weight>(weight, col) + offset;
        atlas_gated::store<Type>(out, base + col, normalized * gamma);
    }
}
"""
_DTYPES = {torch.float32: (0, "f32"), torch.float16: (1, "f16"), torch.bfloat16: (2, "bf16")}
RMSNORM_CU = _STORAGE_CUH + WARP_OPS_CUH + _RMS_BODY + "\n".join(
    f'extern "C" __global__ void atlas_rms_{value_name}_{weight_name}'
    f'(const void* x, const void* w, void* out, int columns, float eps, float offset) {{'
    f'atlas_rms<{value_type}, {weight_type}>(x, w, out, columns, eps, offset);}}'
    for value_type, value_name in _DTYPES.values()
    for weight_type, weight_name in _DTYPES.values()
)


def rms_norm(values: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6,
             gemma: bool = False, block_size: int = 256) -> torch.Tensor:
    """Normalize the last dimension, then multiply by weight (or 1+weight).

    Inputs must be contiguous CUDA FP32/FP16/BF16; weights are an independent
    supported dtype on the same GPU. FP32 intermediates use a scaled sum of
    squares to avoid finite-input overflow. No autograd or CPU fallback.
    """
    if not isinstance(values, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("values and weight must be torch.Tensor instances")
    if values.device.type != "cuda" or weight.device != values.device:
        raise ValueError("values and weight must be on the same CUDA device")
    if values.dtype not in _DTYPES or weight.dtype not in _DTYPES:
        raise ValueError("values and weight must be float32, float16 or bfloat16")
    if values.ndim < 1 or not values.is_contiguous() or not weight.is_contiguous():
        raise ValueError("values and weight must be contiguous; values must have a last dimension")
    columns = values.shape[-1]
    if not 1 <= columns <= 2**31 - 1 or weight.shape != (columns,):
        raise ValueError("weight must match the nonempty last dimension (at most INT_MAX)")
    rows = values.numel() // columns
    if rows > 2**31 - 1:
        raise ValueError("row count must not exceed INT_MAX")
    if values.requires_grad or weight.requires_grad:
        raise ValueError("RMSNorm CUDA kernel is inference-only; detach inputs explicitly")
    if not isinstance(gemma, bool):
        raise ValueError("gemma must be bool")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= 1024:
        raise ValueError("block_size must be in 1..1024")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps must be positive finite float32")
    try:
        epsilon = ctypes.c_float(eps).value
    except OverflowError as error:
        raise ValueError("eps must be positive finite float32") from error
    if not math.isfinite(epsilon) or epsilon < torch.finfo(torch.float32).tiny:
        raise ValueError("eps must be positive normal finite float32")
    with torch.cuda.device(values.device):
        output = torch.empty_like(values)
        if rows == 0:
            return output
        driver = get_driver()
        name = f"atlas_rms_{_DTYPES[values.dtype][1]}_{_DTYPES[weight.dtype][1]}"
        function = driver.get_function(RMSNORM_CU, name, device_idx=values.device.index)
        stream = torch.cuda.current_stream(values.device)
        driver.launch(function, (rows, 1, 1), (block_size, 1, 1),
                      [values, weight, output, ctypes.c_int32(columns),
                       ctypes.c_float(epsilon), ctypes.c_float(float(gemma))],
                      stream_ptr=stream.cuda_stream)
        values.record_stream(stream)
        weight.record_stream(stream)
        return output


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_056_rmsnorm.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_056_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
