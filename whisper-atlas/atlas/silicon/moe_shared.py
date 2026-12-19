"""Native parallel accumulation of shared and weighted routed expert outputs."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.silicon.kernels.rmsnorm_cu import _DTYPES
from atlas.silicon.kernels.swiglu_cu import _HELPERS
from atlas.silicon.nvrtc_driver import get_driver


_BODY = r"""
template<int Type>
__device__ void atlas_merge_experts(const void* shared, const void* routed, const float* weights,
                                    const float* gate, void* out, unsigned long long n,
                                    int hidden, int experts) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        unsigned long long row = i / hidden;
        unsigned col = i % hidden;
        float result = atlas_gated::load<Type>(shared, i) * (gate ? gate[row] : 1.0f);
        for (int expert = 0; expert < experts; ++expert) {
            unsigned long long slot = row * experts + expert;
            result += weights[slot] * atlas_gated::load<Type>(routed, slot * hidden + col);
        }
        atlas_gated::store<Type>(out, i, result);
    }
}
"""
MOE_SHARED_CU = _HELPERS + _BODY + "\n".join(
    f'extern "C" __global__ void atlas_merge_experts_{name}'
    f'(const void* s, const void* r, const float* w, const float* g, void* out,'
    f'unsigned long long n, int hidden, int experts) {{'
    f'atlas_merge_experts<{storage}>(s, r, w, g, out, n, hidden, experts);}}'
    for storage, name in _DTYPES.values()
)


def accumulate_experts(shared: torch.Tensor, routed: torch.Tensor, weights: torch.Tensor, *,
                       shared_gate: torch.Tensor | None = None) -> torch.Tensor:
    """Return ``shared*shared_gate + sum(routed*weights, expert_axis)``.

    Shapes are shared ``[..., hidden]``, routed ``[..., K, hidden]``, weights
    ``[..., K]`` and optional shared_gate ``[...]``. The gate is an already
    computed multiplier, not a sigmoid logit. Weights/gate must be CUDA FP32;
    outputs may be FP32/FP16/BF16. FP32 accumulation stores one final result.
    All storage must be contiguous and colocated; no implicit broadcasting,
    normalization or input mutation occurs. K=0 permits a shared-only branch.
    Expert producers on other streams must be joined by the caller before this
    asynchronous current-stream inference-only operation.
    """
    tensors = (shared, routed, weights) if shared_gate is None else (shared, routed, weights, shared_gate)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("all expert inputs must be torch.Tensor instances")
    if shared.device.type != "cuda" or any(value.device != shared.device for value in tensors):
        raise ValueError("all expert inputs must be on the same CUDA device")
    if shared.dtype not in _DTYPES or routed.dtype != shared.dtype or weights.dtype != torch.float32:
        raise ValueError("expert outputs must share FP32/FP16/BF16 dtype; routing weights must be FP32")
    if shared.ndim < 1 or shared.shape[-1] < 1:
        raise ValueError("shared output must have a nonempty hidden dimension")
    if routed.ndim != shared.ndim + 1 or routed.shape[:-2] != shared.shape[:-1] or routed.shape[-1] != shared.shape[-1]:
        raise ValueError("routed output must have shape [..., K, hidden] matching shared")
    experts, hidden = routed.shape[-2:]
    if experts > 2**31 - 1 or hidden > 2**31 - 1:
        raise ValueError("expert and hidden dimensions must not exceed INT_MAX")
    if weights.shape != routed.shape[:-1]:
        raise ValueError("weights must have shape [..., K]")
    if shared_gate is not None and (shared_gate.shape != shared.shape[:-1] or shared_gate.dtype != torch.float32):
        raise ValueError("shared_gate must be FP32 with shape [...] matching shared tokens")
    if any(not value.is_contiguous() for value in tensors):
        raise ValueError("all expert inputs must be contiguous")
    if any(value.requires_grad for value in tensors):
        raise ValueError("expert accumulation is inference-only; detach inputs explicitly")
    with torch.cuda.device(shared.device):
        output = torch.empty_like(shared)
        count = shared.numel()
        if count == 0:
            return output
        driver = get_driver()
        function = driver.get_function(MOE_SHARED_CU, "atlas_merge_experts_" + _DTYPES[shared.dtype][1],
                                       device_idx=shared.device.index)
        stream = torch.cuda.current_stream(shared.device)
        driver.launch(function, (min((count + 255) // 256, 65535), 1, 1), (256, 1, 1),
                      [shared, routed, weights, shared_gate if shared_gate is not None else ctypes.c_uint64(0),
                       output, ctypes.c_uint64(count), ctypes.c_int32(hidden), ctypes.c_int32(experts)],
                      stream_ptr=stream.cuda_stream)
        for value in tensors:
            value.record_stream(stream)
        return output


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_071_moe_shared.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_071_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
