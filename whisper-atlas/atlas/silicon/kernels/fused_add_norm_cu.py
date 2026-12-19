"""Single-input-pass residual add + RMSNorm using shared FP32 row staging."""
from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.kernels.rmsnorm_cu import RMSNORM_CU, _DTYPES
from atlas.silicon.nvrtc_driver import get_driver
from atlas.silicon.occupancy import _attribute

_MAX_SHARED_MEMORY_PER_BLOCK = 8

_BODY = r"""
template<int Type, int Weight>
__device__ void atlas_add_norm(const void* x, const void* residual, const void* weight,
                              void* out, void* added, int columns, float eps, float offset) {
    extern __shared__ float row[];
    const unsigned long long base = (unsigned long long)blockIdx.x * columns;
    float largest = 0.0f;
    for (unsigned col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float value = atlas_gated::load<Type>(x, base + col) + atlas_gated::load<Type>(residual, base + col);
        row[col] = value;
        largest = fmaxf(largest, fabsf(value));
    }
    largest = atlas_silicon::block_max(largest);
    const float scale = fmaxf(largest, sqrtf(eps));
    float squares = 0.0f;
    for (unsigned col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float value = atlas_rms_ratio(row[col], scale);
        squares += value * value;
    }
    squares = atlas_silicon::block_sum(squares);
    const float inverse = rsqrtf(squares / columns + (eps / scale) / scale);
    for (unsigned col = threadIdx.x; col < (unsigned)columns; col += blockDim.x) {
        float normalized = atlas_rms_ratio(row[col], scale) * inverse;
        float gamma = atlas_gated::load<Weight>(weight, col) + offset;
        atlas_gated::store<Type>(out, base + col, normalized * gamma);
        atlas_gated::store<Type>(added, base + col, row[col]);
    }
}
"""
FUSED_ADD_NORM_CU = RMSNORM_CU + _BODY + "\n".join(
    f'extern "C" __global__ void atlas_add_norm_{value_name}_{weight_name}'
    f'(const void* x, const void* r, const void* w, void* out, void* added, int n, float eps, float offset) {{'
    f'atlas_add_norm<{value_type}, {weight_type}>(x, r, w, out, added, n, eps, offset);}}'
    for value_type, value_name in _DTYPES.values()
    for weight_type, weight_name in _DTYPES.values()
)


def fused_add_rms_norm(values: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, *,
                       eps: float = 1e-6, gemma: bool = False,
                       block_size: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(normalized, added_residual)`` without modifying any input.

    Each input element is read once into a shared FP32 row. Normalization uses
    the FP32 sum before storage rounding; both outputs use the values' dtype.
    FP32/FP16/BF16 weights may have a different supported dtype. A row must fit
    the device's default per-block shared memory (minus 256 bytes of reductions).
    This is an asynchronous, inference-only kernel, not an autograd operation.
    """
    tensors = (values, residual, weight)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("values, residual and weight must be torch.Tensor instances")
    if values.device.type != "cuda" or any(value.device != values.device for value in tensors):
        raise ValueError("all inputs must be on the same CUDA device")
    if values.dtype not in _DTYPES or residual.dtype != values.dtype or weight.dtype not in _DTYPES:
        raise ValueError("values/residual must share FP32/FP16/BF16 dtype; weight must use a supported dtype")
    if (values.ndim < 1 or residual.shape != values.shape
            or any(not value.is_contiguous() for value in tensors)):
        raise ValueError("inputs must be contiguous and values/residual shapes must match")
    columns = values.shape[-1]
    if columns < 1 or weight.shape != (columns,):
        raise ValueError("weight must match the nonempty last dimension")
    rows = values.numel() // columns
    if rows > 2**31 - 1:
        raise ValueError("too many rows")
    if any(value.requires_grad for value in tensors):
        raise ValueError("fused add/RMSNorm is inference-only; detach inputs explicitly")
    if not isinstance(gemma, bool):
        raise ValueError("gemma must be bool")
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
    shared_bytes = columns * 4
    driver = get_driver()
    capacity = _attribute(driver.cuda, values.device.index, _MAX_SHARED_MEMORY_PER_BLOCK) - 256
    if shared_bytes > capacity:
        raise ValueError(f"row needs {shared_bytes} shared bytes; device supports {capacity} after reduction scratch")
    with torch.cuda.device(values.device):
        normalized, added = torch.empty_like(values), torch.empty_like(values)
        if rows == 0:
            return normalized, added
        name = f"atlas_add_norm_{_DTYPES[values.dtype][1]}_{_DTYPES[weight.dtype][1]}"
        function = driver.get_function(FUSED_ADD_NORM_CU, name, device_idx=values.device.index)
        stream = torch.cuda.current_stream(values.device)
        driver.launch(function, (rows, 1, 1), (block_size, 1, 1),
                      [values, residual, weight, normalized, added, ctypes.c_int32(columns),
                       ctypes.c_float(epsilon), ctypes.c_float(float(gemma))],
                      shared_mem=shared_bytes, stream_ptr=stream.cuda_stream)
        for value in tensors:
            value.record_stream(stream)
        return normalized, added


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_058_fused_add_norm.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_058_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
