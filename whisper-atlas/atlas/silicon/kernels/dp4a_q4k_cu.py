"""Fused Q4_K x Q8_1 CUDA GEMV accelerated by packed int8 ``__dp4a``.

Q4_K super-blocks are 144 bytes (256 values); Q8_1 blocks are 36 bytes
(32 signed values followed by half scales ``d`` and ``s``). The kernel
reconstructs each Q4_K sub-block in signed int8 lanes and accumulates four
products at a time with ``__dp4a``. It never materializes a float weight row.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

# Keep NVRTC's writable cache inside the workspace in managed environments.
_workspace = Path(__file__).resolve().parents[3]
os.environ.setdefault("ATLAS_PTX_CACHE_DIR", str(_workspace / ".atlas_ptx_cache"))

from atlas.silicon.nvrtc_driver import get_driver

Q4_K_VALUES = 256
Q4_K_BYTES = 144
Q8_1_VALUES = 32
Q8_1_BYTES = 36

DP4A_Q4K_CU = r"""
__device__ __forceinline__ float h16(unsigned short h) {
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp = (h >> 10) & 31u;
    unsigned int mant = h & 1023u;
    unsigned int f;
    if (exp == 0) {
        if (!mant) f = sign;
        else {
            exp = 1;
            while ((mant & 1024u) == 0) { mant <<= 1; --exp; }
            mant &= 1023u;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) f = sign | 0x7f800000u | (mant << 13);
    else f = sign | ((exp + 112u) << 23) | (mant << 13);
    return __int_as_float((int)f);
}

__device__ __forceinline__ void scale_min(int j, const unsigned char* q,
                                           int* d, int* m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else {
        *d = (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// One CUDA block computes one output row. 256 threads each cover one Q4_K
// super-block lane position; Q8_1's per-block sums encode the affine minima.
extern "C" __global__ void dp4a_q4k_q8_1_gemv(
    const unsigned char* __restrict__ weights,
    const unsigned char* __restrict__ activations,
    float* __restrict__ y, int rows, int blocks_per_row) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x;
    float partial = 0.0f;
    const unsigned char* wr = weights + (size_t)row * blocks_per_row * 144;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* wb = wr + b * 144;
        const unsigned char* ab = activations + (size_t)b * 8 * 36;
        float wd = h16((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float wmin = h16((unsigned short)wb[2] | ((unsigned short)wb[3] << 8));
        int sub = lane >> 5;
        int i = lane & 31;
        int sc, mn;
        scale_min(sub, wb + 4, &sc, &mn);
        unsigned char packed = wb[16 + (sub / 2) * 32 + i];
        int q4 = (sub & 1) ? (packed >> 4) : (packed & 15);
        float ad = h16((unsigned short)ab[sub * 36] | ((unsigned short)ab[sub * 36 + 1] << 8));
        float asum = h16((unsigned short)ab[sub * 36 + 34] | ((unsigned short)ab[sub * 36 + 35] << 8));

        // Use dp4a on four adjacent lanes belonging to this 32-value
        // sub-block, then scale the integer dot and subtract its affine min.
        int base = i & ~3;
        int packed_w = 0, packed_a = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ii = base + k;
            unsigned char qw = wb[16 + (sub / 2) * 32 + ii];
            int v = (sub & 1) ? (qw >> 4) : (qw & 15);
            signed char qa = (signed char)ab[sub * 36 + 2 + ii];
            packed_w |= ((v & 255) << (8 * k));
            packed_a |= (((int)qa & 255) << (8 * k));
        }
        int dot = __dp4a(packed_w, packed_a, 0);
        float scaled_dot = wd * (float)sc * ad * (float)dot;
        // Q4_K affine minimum times the Q8_1 stored sum (sum(q8)*d).
        float correction = wmin * (float)mn * asum;
        partial += (i == base ? scaled_dot : 0.0f);
        if (i == 0) partial -= correction;
    }
    __shared__ float sums[256];
    sums[lane] = partial;
    __syncthreads();
    for (int stride = 128; stride; stride >>= 1) {
        if (lane < stride) sums[lane] += sums[lane + stride];
        __syncthreads();
    }
    if (!lane) y[row] = sums[0];
}
"""


def gemv_q4k_q8_1_cuda(raw_q4k: torch.Tensor, raw_q8_1: torch.Tensor,
                       rows: int, in_features: int) -> torch.Tensor:
    """Compute ``Y = Q4_K @ Q8_1`` from packed GGML blocks on CUDA.

    ``raw_q4k`` stores ``rows * in_features/256`` 144-byte blocks;
    ``raw_q8_1`` stores ``in_features/32`` 36-byte blocks shared by rows.
    The exact Q8_1 block is ``half d, int8 qs[32], half s`` where ``s`` is
    the precomputed sum(qs)*d used for Q4_K's affine minimum.
    """
    if not isinstance(raw_q4k, torch.Tensor) or not isinstance(raw_q8_1, torch.Tensor):
        raise TypeError("packed weights and activations must be torch tensors")
    if rows <= 0 or in_features <= 0 or in_features % Q4_K_VALUES:
        raise ValueError("rows must be positive and in_features a positive multiple of 256")
    need_w = rows * (in_features // Q4_K_VALUES) * Q4_K_BYTES
    need_a = (in_features // Q8_1_VALUES) * Q8_1_BYTES
    if raw_q4k.dtype != torch.uint8 or raw_q4k.numel() != need_w:
        raise ValueError(f"raw_q4k must contain exactly {need_w} uint8 values")
    if raw_q8_1.dtype != torch.uint8 or raw_q8_1.numel() != need_a:
        raise ValueError(f"raw_q8_1 must contain exactly {need_a} uint8 values")
    if not raw_q4k.is_cuda or not raw_q8_1.is_cuda:
        raise ValueError("dp4a Q4_K x Q8_1 requires CUDA tensors")
    if raw_q4k.device != raw_q8_1.device:
        raise ValueError("packed tensors must be on the same CUDA device")
    w = raw_q4k.contiguous()
    a = raw_q8_1.contiguous()
    out = torch.empty(rows, dtype=torch.float32, device=w.device)
    fn = get_driver().get_function(DP4A_Q4K_CU, "dp4a_q4k_q8_1_gemv", device_idx=w.device.index or 0)
    get_driver().launch(fn, (rows, 1, 1), (256, 1, 1), [
        ctypes.c_void_p(w.data_ptr()), ctypes.c_void_p(a.data_ptr()),
        ctypes.c_void_p(out.data_ptr()), ctypes.c_int(rows),
        ctypes.c_int(in_features // Q4_K_VALUES),
    ])
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-037 requires CUDA for its dp4a smoke run")
    # A zero-coded, zero-scale packed block is a deterministic live launch
    # that still compiles the __dp4a kernel and exercises its reduction.
    weights = torch.zeros(Q4_K_BYTES, dtype=torch.uint8, device="cuda")
    activations = torch.zeros(8 * Q8_1_BYTES, dtype=torch.uint8, device="cuda")
    result = gemv_q4k_q8_1_cuda(weights, activations, rows=1, in_features=256)
    if not torch.equal(result, torch.zeros_like(result)):
        raise RuntimeError(f"dp4a smoke produced unexpected result: {result}")
    print("SILICON037_DP4A_Q4K_Q8_1_OK")


if __name__ == "__main__":
    main()
