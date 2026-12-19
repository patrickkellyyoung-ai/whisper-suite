"""Tiled streaming FlashAttention-style CUDA prefill (GQA/MQA).

Each CTA computes one query row and streams KV tiles through an online
max/normalizer/value update. No quadratic score or probability tensor is
materialized. Inputs are float32 Q ``[B,Hq,Sq,D]`` and K/V
``[B,Hkv,Sk,D]``; causal queries are aligned to the final Sq cache positions.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import torch

_workspace = Path(__file__).resolve().parents[3]
os.environ.setdefault("ATLAS_PTX_CACHE_DIR", str(_workspace / ".atlas_ptx_cache"))

from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402

KEY_TILE = 16

FLASH_PREFILL_CU = r"""
extern "C" __global__ void flash_prefill_f32(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out,
    int batch, int q_heads, int kv_heads, int q_len, int kv_len,
    int dim, int causal, int window, float scale) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int qi = blockIdx.z;
    int d = threadIdx.x;
    if (hq >= q_heads || b >= batch || qi >= q_len) return;
    int hkv = hq / (q_heads / kv_heads);
    int causal_end = causal ? (kv_len - q_len + qi) : (kv_len - 1);
    int start = 0;
    if (window > 0) {
        int window_start = causal_end - window + 1;
        if (window_start > start) start = window_start;
    }
    if (start < 0) start = 0;
    __shared__ float reduction[256];
    __shared__ float state[3]; // running max, normalizer, old-rescale
    float acc = 0.0f;
    if (d == 0) { state[0] = -3.402823466e+38f; state[1] = 0.0f; state[2] = 0.0f; }
    __syncthreads();
    const float* qrow = q + (((size_t)b * q_heads + hq) * q_len + qi) * dim;
    // Iterate KV in fixed tiles while retaining a stable online softmax state.
    for (int tile = start; tile <= causal_end; tile += 16) {
        int tile_end = tile + 16;
        if (tile_end > causal_end + 1) tile_end = causal_end + 1;
        for (int t = tile; t < tile_end; ++t) {
            const float* krow = k + (((size_t)b * kv_heads + hkv) * kv_len + t) * dim;
            reduction[d] = d < dim ? qrow[d] * krow[d] : 0.0f;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (d < stride) reduction[d] += reduction[d + stride];
                __syncthreads();
            }
            if (d == 0) {
                float score = reduction[0] * scale;
                float next_m = fmaxf(state[0], score);
                float alpha = state[1] == 0.0f ? 0.0f : expf(state[0] - next_m);
                float beta = expf(score - next_m);
                state[0] = next_m;
                state[1] = alpha * state[1] + beta;
                state[2] = alpha;
                reduction[0] = beta;
            }
            __syncthreads();
            float alpha = state[2];
            float beta = reduction[0];
            const float* vrow = v + (((size_t)b * kv_heads + hkv) * kv_len + t) * dim;
            if (d < dim) acc = alpha * acc + beta * vrow[d];
            __syncthreads();
        }
    }
    if (d < dim) out[(((size_t)b * q_heads + hq) * q_len + qi) * dim + d] = acc / state[1];
}
"""


def flash_prefill(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                  causal: bool = True, sliding_window: int = 0,
                  scale: float | None = None) -> torch.Tensor:
    """Compute prefill attention for grouped query or multi-query heads.

    Causal query index ``i`` maps to KV index ``Sk-Sq+i`` (useful when K/V
    include a cached prefix). ``sliding_window=0`` disables windowing.
    """
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("q, k, and v must be torch tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q [B,Hq,Sq,D] and k/v [B,Hkv,Sk,D]")
    batch, q_heads, q_len, dim = q.shape
    kb, kv_heads, kv_len, kd = k.shape
    if min(batch, q_heads, kv_heads, q_len, kv_len, dim) <= 0:
        raise ValueError("attention dimensions must be positive")
    if kb != batch or v.shape != k.shape or kd != dim:
        raise ValueError("q, k, and v shapes are incompatible")
    if q_heads % kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    if causal and kv_len < q_len:
        raise ValueError("causal prefill requires kv_len >= q_len")
    if dim > 256:
        raise ValueError("head dimension must be at most 256")
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or not 0 <= sliding_window <= 2**31 - 1:
        raise ValueError("sliding_window must be a nonnegative int32 integer")
    if not all(t.is_cuda for t in (q, k, v)):
        raise ValueError("flash_prefill requires CUDA tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not all(t.dtype == torch.float32 for t in (q, k, v)):
        raise TypeError("q, k, and v must have dtype torch.float32")
    actual_scale = float(scale) if scale is not None else 1.0 / math.sqrt(dim)
    actual_scale = ctypes.c_float(actual_scale).value
    if not math.isfinite(actual_scale) or actual_scale <= 0:
        raise ValueError("scale must be finite and positive in float32")

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(qc)
    with torch.cuda.device(q.device):
        driver = get_driver()
        fn = driver.get_function(FLASH_PREFILL_CU, "flash_prefill_f32", device_idx=q.device.index)
        stream = torch.cuda.current_stream(q.device)
        driver.launch(fn, (q_heads, batch, q_len), (256, 1, 1), [
            qc, kc, vc, out,
            ctypes.c_int(batch), ctypes.c_int(q_heads), ctypes.c_int(kv_heads),
            ctypes.c_int(q_len), ctypes.c_int(kv_len), ctypes.c_int(dim),
            ctypes.c_int(1 if causal else 0), ctypes.c_int(sliding_window),
            ctypes.c_float(actual_scale),
        ], stream_ptr=stream.cuda_stream)
        for value in (qc, kc, vc):
            value.record_stream(stream)
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-063 requires CUDA for its prefill smoke run")
    q = torch.zeros((1, 1, 3, 8), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, 1, 3, 8), dtype=torch.float32, device="cuda")
    v = torch.arange(24, dtype=torch.float32, device="cuda").view(1, 1, 3, 8)
    result = flash_prefill(q, k, v, causal=True)
    expected = torch.stack((v[0, 0, 0], v[0, 0, :2].mean(0), v[0, 0].mean(0))).view(1, 1, 3, 8)
    if not torch.allclose(result, expected):
        raise RuntimeError("FlashAttention prefill smoke mismatch")
    print("SILICON063_FLASH_PREFILL_OK")


if __name__ == "__main__":
    main()
