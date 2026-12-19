"""Native fused affine LayerNorm and per-head Q/K RMSNorm."""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.kernels.rmsnorm_cu import RMSNORM_CU, _DTYPES, rms_norm
from atlas.silicon.nvrtc_driver import get_driver


_BODY = r"""
template<int Type, int Weight>
__device__ void atlas_layer_norm(const void* x, const void* weight, const void* bias,
                                void* out, int columns, float eps) {
    const unsigned long long base = (unsigned long long)blockIdx.x * columns;
    const float anchor = atlas_gated::load<Type>(x, base) * 0.5f;
    float largest = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float delta = atlas_gated::load<Type>(x, base + col) * 0.5f - anchor;
        largest = fmaxf(largest, fabsf(delta));
    }
    largest = atlas_silicon::block_max(largest);
    // Center at the first input before reduction to retain small variations
    // around a large offset. Half-differences cannot overflow for finite inputs.
    const float scale = fmaxf(largest, sqrtf(eps) * 0.5f);
    float mean = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float delta = atlas_gated::load<Type>(x, base + col) * 0.5f - anchor;
        mean += atlas_rms_ratio(delta, scale);
    }
    mean = atlas_silicon::block_sum(mean) / columns;
    float variance = 0.0f;
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float delta = atlas_gated::load<Type>(x, base + col) * 0.5f - anchor;
        float centered = atlas_rms_ratio(delta, scale) - mean;
        variance += centered * centered;
    }
    variance = atlas_silicon::block_sum(variance) / columns;
    const float inv = variance == 0.0f ? 0.0f : rsqrtf(variance + ((eps / scale) / scale) * 0.25f);
    for (unsigned long long col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float delta = atlas_gated::load<Type>(x, base + col) * 0.5f - anchor;
        float normalized = (atlas_rms_ratio(delta, scale) - mean) * inv;
        float result = normalized * atlas_gated::load<Weight>(weight, col);
        if (bias) result += atlas_gated::load<Weight>(bias, col);
        atlas_gated::store<Type>(out, base + col, result);
    }
}
"""
LAYERNORM_CU = RMSNORM_CU + _BODY + "\n".join(
    f'extern "C" __global__ void atlas_layer_norm_{value_name}_{weight_name}'
    f'(const void* x, const void* w, const void* b, void* out, int n, float eps) {{'
    f'atlas_layer_norm<{value_type}, {weight_type}>(x, w, b, out, n, eps);}}'
    for value_type, value_name in _DTYPES.values()
    for weight_type, weight_name in _DTYPES.values()
)


def layer_norm(values: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None, *,
               eps: float = 1e-5, block_size: int = 256) -> torch.Tensor:
    """Fused biased-variance LayerNorm over the last dimension, inference only.

    All storage is contiguous CUDA FP32/FP16/BF16; weight and optional bias must
    share a dtype and match the last dimension. Reductions and affine math are
    FP32. Inputs are never modified. The caller's current stream is respected.
    """
    tensors = (values, weight) if bias is None else (values, weight, bias)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all inputs must be torch.Tensor instances")
    if values.device.type != "cuda" or any(value.device != values.device for value in tensors):
        raise ValueError("all inputs must be on the same CUDA device")
    if any(value.dtype not in _DTYPES for value in tensors) or (bias is not None and bias.dtype != weight.dtype):
        raise ValueError("inputs must use FP32/FP16/BF16; bias and weight must share dtype")
    if values.ndim < 1 or any(not value.is_contiguous() for value in tensors):
        raise ValueError("inputs must be contiguous and values must have a last dimension")
    columns = values.shape[-1]
    if (not 1 <= columns <= 2**31 - 1 or weight.shape != (columns,)
            or (bias is not None and bias.shape != weight.shape)):
        raise ValueError("weight and bias must match the nonempty last dimension (at most INT_MAX)")
    rows = values.numel() // columns
    if rows > 2**31 - 1 or any(value.requires_grad for value in tensors):
        raise ValueError("inference-only inputs must not require gradients or exceed INT_MAX rows")
    if isinstance(block_size, bool) or not isinstance(block_size, int) or not 1 <= block_size <= 1024:
        raise ValueError("block_size must be in 1..1024")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError("eps must be positive normal finite float32")
    try:
        epsilon = ctypes.c_float(eps).value
    except OverflowError as error:
        raise ValueError("eps must be positive normal finite float32") from error
    if not math.isfinite(epsilon) or epsilon < torch.finfo(torch.float32).tiny:
        raise ValueError("eps must be positive normal finite float32")
    with torch.cuda.device(values.device):
        output = torch.empty_like(values)
        if rows == 0:
            return output
        driver = get_driver()
        name = f"atlas_layer_norm_{_DTYPES[values.dtype][1]}_{_DTYPES[weight.dtype][1]}"
        function = driver.get_function(LAYERNORM_CU, name, device_idx=values.device.index)
        stream = torch.cuda.current_stream(values.device)
        driver.launch(function, (rows, 1, 1), (block_size, 1, 1),
                      [values, weight, bias if bias is not None else ctypes.c_uint64(0), output,
                       ctypes.c_int32(columns), ctypes.c_float(epsilon)], stream_ptr=stream.cuda_stream)
        for value in tensors:
            value.record_stream(stream)
        return output


def qk_rms_norm(query: torch.Tensor, key: torch.Tensor, query_weight: torch.Tensor,
                key_weight: torch.Tensor, *, eps: float = 1e-6,
                gemma: bool = False, block_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply learned per-head RMSNorm independently to Q and K last dimensions.

    Q/K may have different head and sequence counts (GQA and cached decode).
    Two native launches use the same verified fused RMSNorm implementation.
    """
    if not isinstance(query, torch.Tensor) or not isinstance(key, torch.Tensor):
        raise TypeError("query and key must be tensors")
    if (query.ndim < 2 or key.ndim < 2 or query.shape[-1] != key.shape[-1]
            or query.device != key.device or query.dtype != key.dtype):
        raise ValueError("Q/K must share device, dtype and head dimension, with rank at least two")
    return (rms_norm(query, query_weight, eps=eps, gemma=gemma, block_size=block_size),
            rms_norm(key, key_weight, eps=eps, gemma=gemma, block_size=block_size))


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_057_qknorm.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_057_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
