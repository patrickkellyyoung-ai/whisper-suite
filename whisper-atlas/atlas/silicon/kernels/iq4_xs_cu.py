"""NVRTC IQ4_XS lookup-table dequantization fused with CUDA GEMV.

Weights remain in their GGML-packed 136-byte / 256-value super-block format
throughout execution. Each CUDA block computes one output row, decodes its
quantized values directly from device memory, multiplies by the input vector,
and reduces partial sums without materializing a floating-point weight matrix.
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

import torch

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
os.environ.setdefault("ATLAS_PTX_CACHE_DIR", str(_ROOT / ".atlas_ptx_cache"))

from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402

QK_K = 256
IQ4_XS_BLOCK_BYTES = 136
IQ4_XS_GEMV_CU = r"""
__device__ __forceinline__ float atlas_half_bits_to_float(unsigned short h) {
    const unsigned int sign = (static_cast<unsigned int>(h & 0x8000u)) << 16;
    unsigned int exponent = (h >> 10) & 31u;
    unsigned int mantissa = h & 1023u;
    unsigned int bits;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((mantissa & 1024u) == 0u) { mantissa <<= 1; --e; }
            mantissa &= 1023u;
            bits = sign | (static_cast<unsigned int>(e + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return __uint_as_float(bits);
}

extern "C" __global__ void iq4_xs_gemv_f32(
    const unsigned char* __restrict__ packed,
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows,
    int k
) {
    __shared__ float partial[256];
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    if (row >= rows) return;

    const int blocks_per_row = k / 256;
    float acc = 0.0f;
    for (int index = lane; index < k; index += blockDim.x) {
        const int block_index = index / 256;
        const int in_block = index % 256;
        const int subblock = in_block / 32;
        const int within = in_block % 32;
        const unsigned char* block = packed +
            (static_cast<size_t>(row) * blocks_per_row + block_index) * 136;

        const unsigned short d_bits = static_cast<unsigned short>(block[0]) |
                                      (static_cast<unsigned short>(block[1]) << 8);
        const float d = atlas_half_bits_to_float(d_bits);
        const unsigned int scales_h =
            static_cast<unsigned int>(block[2]) |
            (static_cast<unsigned int>(block[3]) << 8);
        const unsigned int scale_byte = block[4 + subblock / 2];
        const unsigned int scale_low = (scale_byte >> ((subblock & 1) * 4)) & 15u;
        const unsigned int scale_high = ((scales_h >> (subblock * 2)) & 3u) << 4;
        const float scale = d * (static_cast<float>(scale_low | scale_high) - 32.0f);

        const int q_index = subblock * 16 + (within & 15);
        const unsigned int q_byte = block[8 + q_index];
        const unsigned int code = (within < 16) ? (q_byte & 15u) : (q_byte >> 4);
        const float lut[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
               1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
        };
        acc = fmaf(x[index], scale * lut[code], acc);
    }

    partial[lane] = acc;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (lane < stride) partial[lane] += partial[lane + stride];
        __syncthreads();
    }
    if (lane == 0) y[row] = partial[0];
}
"""


def _validate(w_bytes: Any, x: Any, rows: int, k: int) -> tuple[bytes, torch.Tensor]:
    if isinstance(rows, bool) or not isinstance(rows, int) or rows <= 0:
        raise ValueError("rows must be a positive integer")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0 or k % QK_K:
        raise ValueError("k must be a positive multiple of 256")
    if not isinstance(w_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("w_bytes must be bytes-like packed IQ4_XS data")
    expected = rows * (k // QK_K) * IQ4_XS_BLOCK_BYTES
    packed = bytes(w_bytes)
    if len(packed) != expected:
        raise ValueError(f"expected exactly {expected} IQ4_XS bytes, got {len(packed)}")
    try:
        vector = torch.as_tensor(x, dtype=torch.float32)
    except (TypeError, ValueError, RuntimeError) as exc:
        raise TypeError("x must contain real numeric values") from exc
    if vector.ndim != 1 or vector.numel() != k:
        raise ValueError(f"x must have shape ({k},), got {tuple(vector.shape)}")
    if not torch.isfinite(vector).all().item():
        raise ValueError("x must contain only finite values")
    return packed, vector


def iq4_xs_gemv_cuda(
    w_bytes: bytes | bytearray | memoryview,
    x: Any,
    rows: int,
    k: int,
    *,
    device: str | torch.device = "cuda:0",
    driver: Any | None = None,
) -> torch.Tensor:
    """Return ``dequantize_iq4_xs(w_bytes).reshape(rows, k) @ x`` on CUDA.

    The packed weights and input are uploaded once; the NVRTC kernel fuses
    nibble lookup, sub-scale application, multiplication, and row reduction.
    """
    packed, vector = _validate(w_bytes, x, rows, k)
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("iq4_xs_gemv_cuda requires a CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    device_index = dev.index if dev.index is not None else torch.cuda.current_device()
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise ValueError(f"CUDA device index {device_index} is unavailable")
    drv = driver or get_driver()
    torch.cuda.set_device(device_index)
    packed_gpu = torch.frombuffer(bytearray(packed), dtype=torch.uint8).to(dev)
    x_gpu = vector.to(device=dev, dtype=torch.float32).contiguous()
    out = torch.empty((rows,), device=dev, dtype=torch.float32)
    kernel = drv.get_function(IQ4_XS_GEMV_CU, "iq4_xs_gemv_f32", device_idx=device_index)
    drv.launch(
        kernel,
        (rows, 1, 1),
        (256, 1, 1),
        [packed_gpu, x_gpu, out, ctypes.c_int32(rows), ctypes.c_int32(k)],
        shared_mem=256 * 4,
        stream_ptr=torch.cuda.current_stream(device_index).cuda_stream,
    )
    return out


def main() -> int:
    import numpy as np
    rng = np.random.default_rng(30)
    packed = bytearray(rng.integers(0, 256, size=IQ4_XS_BLOCK_BYTES, dtype=np.uint8).tobytes())
    packed[:2] = np.float16(0.01).tobytes()
    vector = torch.from_numpy(rng.normal(0, 0.02, size=QK_K).astype(np.float32))
    result = iq4_xs_gemv_cuda(packed, vector, 1, QK_K)
    if result.shape != (1,) or not torch.isfinite(result).all().item():
        raise RuntimeError("IQ4_XS CUDA GEMV smoke produced an invalid result")
    print("SILICON030_IQ4_XS_CU_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
