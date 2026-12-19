"""Streaming FlashAttention-style single-token CUDA decode (GQA/MQA).

One CTA owns a batch/query-head pair. It streams the selected KV positions,
updates online max/sum state and the value accumulator, and writes one output
head without creating a score or probability matrix. Q, K, and V use float32
contiguous layouts ``[batch, heads, dim]`` and ``[batch, kv_heads, seq, dim]``.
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

FLASH_DECODE_CU = r"""
extern "C" __global__ void flash_decode_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int batch, int q_heads, int kv_heads, int seq, int dim,
    int window, float scale) {
    int hq = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;
    if (hq >= q_heads || b >= batch) return;
    int hkv = hq / (q_heads / kv_heads);
    int start = (window > 0 && window < seq) ? seq - window : 0;
    __shared__ float reduction[256];
    __shared__ float state[3]; // alpha, beta, running maximum/sum are updated below
    float acc = 0.0f;
    if (d == 0) { state[0] = -3.402823466e+38f; state[1] = 0.0f; state[2] = 0.0f; }
    __syncthreads();
    const float* qrow = q + ((size_t)b * q_heads + hq) * dim;
    for (int t = start; t < seq; ++t) {
        const float* krow = k + (((size_t)b * kv_heads + hkv) * seq + t) * dim;
        reduction[d] = (d < dim) ? qrow[d] * krow[d] : 0.0f;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (d < stride) reduction[d] += reduction[d + stride];
            __syncthreads();
        }
        if (d == 0) {
            float score = reduction[0] * scale;
            float old_m = state[0];
            float next_m = fmaxf(old_m, score);
            float alpha = (state[1] == 0.0f) ? 0.0f : expf(old_m - next_m);
            float beta = expf(score - next_m);
            state[0] = next_m;
            state[1] = alpha * state[1] + beta;
            state[2] = alpha;
            reduction[0] = beta;
        }
        __syncthreads();
        float beta = reduction[0];
        float alpha = state[2];
        const float* vrow = v + (((size_t)b * kv_heads + hkv) * seq + t) * dim;
        if (d < dim) acc = alpha * acc + beta * vrow[d];
        __syncthreads();
    }
    if (d < dim) out[((size_t)b * q_heads + hq) * dim + d] = acc / state[1];
}
"""


def flash_decode(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
                 sliding_window: int = 0, scale: float | None = None) -> torch.Tensor:
    """Attend one query position to a shared KV cache using CUDA online softmax.

    ``q`` is ``[B,Hq,D]`` and ``k``/``v`` are ``[B,Hkv,S,D]``. Query heads
    must be divisible by KV heads; ``Hkv=1`` is MQA and ``Hq>Hkv`` is GQA.
    A positive ``sliding_window`` attends only to the last N cache positions.
    """
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        raise TypeError("q, k, and v must be torch tensors")
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("expected q [B,Hq,D] and k/v [B,Hkv,S,D]")
    batch, q_heads, dim = q.shape
    kb, kv_heads, seq, kd = k.shape
    if batch <= 0 or q_heads <= 0 or kv_heads <= 0 or seq <= 0 or dim <= 0:
        raise ValueError("attention dimensions must be positive")
    if kb != batch or v.shape != k.shape or kd != dim:
        raise ValueError("q, k, and v shapes are incompatible")
    if q_heads % kv_heads:
        raise ValueError("query head count must be divisible by KV head count")
    if dim > 256:
        raise ValueError("head dimension must be at most 256")
    if isinstance(sliding_window, bool) or not isinstance(sliding_window, int) or not 0 <= sliding_window <= 2**31 - 1:
        raise ValueError("sliding_window must be a nonnegative int32 integer")
    if not all(t.is_cuda for t in (q, k, v)):
        raise ValueError("flash_decode requires CUDA tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, and v must be on the same CUDA device")
    if not all(t.dtype == torch.float32 for t in (q, k, v)):
        raise TypeError("q, k, and v must have dtype torch.float32")
    actual_scale = float(scale) if scale is not None else 1.0 / math.sqrt(dim)
    actual_scale = ctypes.c_float(actual_scale).value
    if not math.isfinite(actual_scale) or actual_scale <= 0:
        raise ValueError("scale must be finite and positive in float32")

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    out = torch.empty_like(q_c)
    with torch.cuda.device(q.device):
        driver = get_driver()
        fn = driver.get_function(FLASH_DECODE_CU, "flash_decode_f32", device_idx=q.device.index)
        stream = torch.cuda.current_stream(q.device)
        driver.launch(fn, (q_heads, batch, 1), (256, 1, 1), [
            q_c, k_c, v_c, out,
            ctypes.c_int(batch), ctypes.c_int(q_heads), ctypes.c_int(kv_heads),
            ctypes.c_int(seq), ctypes.c_int(dim), ctypes.c_int(sliding_window),
            ctypes.c_float(actual_scale),
        ], stream_ptr=stream.cuda_stream)
        for value in (q_c, k_c, v_c):
            value.record_stream(stream)
    return out


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-062 requires CUDA for its decode smoke run")
    q = torch.zeros((1, 1, 8), dtype=torch.float32, device="cuda")
    k = torch.zeros((1, 1, 3, 8), dtype=torch.float32, device="cuda")
    v = torch.ones_like(k)
    result = flash_decode(q, k, v)
    if not torch.allclose(result, torch.ones_like(result)):
        raise RuntimeError(f"FlashAttention decode smoke mismatch: {result}")
    print("SILICON062_FLASH_DECODE_OK")


if __name__ == "__main__":
    main()
