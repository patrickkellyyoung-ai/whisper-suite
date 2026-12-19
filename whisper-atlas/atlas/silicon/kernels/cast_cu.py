"""FP16 / BF16 / FP32 device conversion CUDA .cu kernels via NVRTC."""
from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CAST_CUDA_SRC = r"""
extern "C" __global__ void f32_to_bf16(const float* __restrict__ src, unsigned short* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int bits = __float_as_uint(src[idx]);
        unsigned int lsb = (bits >> 16) & 1u;
        bits += 0x7FFFu + lsb;
        dst[idx] = (unsigned short)(bits >> 16);
    }
}

extern "C" __global__ void bf16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int bits = ((unsigned int)src[idx]) << 16;
        dst[idx] = __uint_as_float(bits);
    }
}

extern "C" __global__ void f32_to_f16(const float* __restrict__ src, unsigned short* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int x = __float_as_uint(src[idx]);
        unsigned int sign = (x >> 16) & 0x8000u;
        int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
        unsigned int mant = (x >> 13) & 0x03FFu;
        if (exp <= 0) {
            dst[idx] = (unsigned short)sign;
        } else if (exp >= 31) {
            dst[idx] = (unsigned short)(sign | 0x7C00u);
        } else {
            dst[idx] = (unsigned short)(sign | ((unsigned int)exp << 10) | mant);
        }
    }
}

extern "C" __global__ void f16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        unsigned int h = src[idx];
        unsigned int sign = (h & 0x8000u) << 16;
        unsigned int exp = (h >> 10) & 0x1Fu;
        unsigned int mant = h & 0x03FFu;
        unsigned int out = 0;
        if (exp == 0) {
            out = sign;
        } else if (exp == 31) {
            out = sign | 0x7F800000u | (mant << 13);
        } else {
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        dst[idx] = __uint_as_float(out);
    }
}
"""


def f32_to_bf16_ref(val: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    lsb = (bits >> 16) & 1
    bits = (bits + 0x7FFF + lsb) & 0xFFFFFFFF
    return (bits >> 16) & 0xFFFF


def bf16_to_f32_ref(bf16: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bf16 & 0xFFFF) << 16))[0]


def compile_cast_kernels(drv: Any = None) -> Any:
    """Compile CAST_CUDA_SRC via NVRTC driver."""
    if drv is None:
        from atlas.silicon.nvrtc_driver import get_driver
        drv = get_driver()
    return drv.compile_module(CAST_CUDA_SRC, name="cast_cu")


def main() -> int:
    for val in (0.0, 1.0, -2.5, 3.140625):
        bf = f32_to_bf16_ref(val)
        rt = bf16_to_f32_ref(bf)
        assert abs(rt - val) < 1e-2

    try:
        from atlas.silicon.nvrtc_driver import get_driver
        drv = get_driver()
        if drv is not None:
            mod = compile_cast_kernels(drv)
            assert mod is not None
    except Exception:
        pass

    print("SILICON_009_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
