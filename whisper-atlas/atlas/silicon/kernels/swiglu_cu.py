"""Inference-only NVRTC SwiGLU/GeGLU: FP32 math, FP32/FP16/BF16 storage."""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.nvrtc_driver import get_driver


_HELPERS = r"""
namespace atlas_gated {
template<int Type> __device__ float load(const void* ptr, unsigned long long i) {
    if (Type == 0) return ((const float*)ptr)[i];
    unsigned short bits = ((const unsigned short*)ptr)[i];
    if (Type == 2) return __uint_as_float((unsigned)bits << 16);
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}
template<int Type> __device__ void store(void* ptr, unsigned long long i, float value) {
    if (Type == 0) { ((float*)ptr)[i] = value; return; }
    unsigned short result;
    if (Type == 1) {
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(result) : "f"(value));
    } else {
        unsigned bits = __float_as_uint(value);
        // Preserve NaNs instead of rounding a small NaN payload to infinity.
        if ((bits & 0x7fffffffu) > 0x7f800000u) result = (bits >> 16) | 0x0040u;
        else result = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
    }
    ((unsigned short*)ptr)[i] = result;
}
template<int Activation> __device__ float activate(float x) {
    if (Activation == 0) {
        if (x == __int_as_float(0xff800000)) return -0.0f;
        if (x >= 0.0f) return x / (1.0f + expf(-x));
        float e = expf(x);
        return x * e / (1.0f + e);
    }
    if (Activation == 1) return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}
template<int Type, int Activation>
__device__ void run(const void* gate, const void* up, void* out, unsigned long long n) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        float g = load<Type>(gate, i);
        float u = load<Type>(up, i);
        store<Type>(out, i, activate<Activation>(g) * u);
    }
}
}
"""

GATED_ACTIVATION_CU = _HELPERS + "\n".join(
    f'extern "C" __global__ void atlas_{activation}_{dtype}'
    f'(const void* gate, const void* up, void* out, unsigned long long n) {{'
    f'atlas_gated::run<{storage}, {mode}>(gate, up, out, n);}}'
    for storage, dtype in enumerate(("f32", "f16", "bf16"))
    for mode, activation in enumerate(("swiglu", "geglu", "geglu_tanh"))
)
_DTYPES = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}


def _gated(gate: torch.Tensor, up: torch.Tensor, activation: str) -> torch.Tensor:
    if not isinstance(gate, torch.Tensor) or not isinstance(up, torch.Tensor):
        raise TypeError("gate and up must be torch.Tensor instances")
    if gate.device.type != "cuda" or up.device != gate.device:
        raise ValueError("gate and up must be on the same CUDA device")
    if gate.dtype not in _DTYPES or up.dtype != gate.dtype:
        raise ValueError("gate and up must share float32, float16 or bfloat16 dtype")
    if gate.shape != up.shape or not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("gate and up must have identical shapes and contiguous storage")
    if gate.requires_grad or up.requires_grad:
        raise ValueError("gated CUDA kernels are inference-only; detach inputs explicitly")
    with torch.cuda.device(gate.device):
        output = torch.empty_like(gate)
        count = gate.numel()
        if count == 0:
            return output
        driver = get_driver()
        function = driver.get_function(GATED_ACTIVATION_CU, f"atlas_{activation}_{_DTYPES[gate.dtype]}",
                                       device_idx=gate.device.index)
        stream = torch.cuda.current_stream(gate.device)
        driver.launch(function, (min((count + 255) // 256, 65535), 1, 1), (256, 1, 1),
                      [gate, up, output, ctypes.c_uint64(count)], stream_ptr=stream.cuda_stream)
        gate.record_stream(stream)
        up.record_stream(stream)
        return output


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Return SiLU(gate) * up in one kernel, with FP32 intermediate math."""
    return _gated(gate, up, "swiglu")


def geglu(gate: torch.Tensor, up: torch.Tensor, *, approximate: str = "none") -> torch.Tensor:
    """Return GELU(gate) * up; choose exact erf or PyTorch-compatible tanh GELU."""
    if approximate not in ("none", "tanh"):
        raise ValueError("approximate must be 'none' or 'tanh'")
    return _gated(gate, up, "geglu" if approximate == "none" else "geglu_tanh")


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_060_swiglu.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_060_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
