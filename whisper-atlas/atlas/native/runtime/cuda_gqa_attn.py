"""CUDA grouped-query attention (GQA) for decode and prefill (ATLAS3-049).

Computes ``out[h, i] = softmax_j(scale * q[h,i] . k[kv(h), j]) @ v[kv(h), :]``
over keys ``j``, where ``kv(h) = h // (n_heads // n_kv)`` shares one KV head
across a group of query heads. With ``causal=True`` a query at absolute
position ``pos0 + i`` may only see keys ``j <= pos0 + i``.

* Decode:  ``q_len == 1`` with ``pos0 = S - 1`` (one new token over the cache).
* Prefill: ``q_len == S`` with ``pos0 = 0`` (the whole prompt at once).

Two kernels, compiled with NVRTC through the project's shared CudaDriverBridge:

1. ``attn_scores``      - one block per (query row, head) writes the scaled
   scores for every key into a workspace row. Masked keys get -inf.
2. ``attn_softmax_out`` - same grid. It takes the max and the sum with block
   reductions, normalises the row in place, then each thread owns output
   dimensions and accumulates the V-weighted sum.

This is a two-pass kernel that materialises each score row. It is not a
tiled, online-softmax Flash kernel, so its memory grows with the key length.
``gqa_attention_reference`` is a float64 host oracle.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]   # .../whisper_atlas
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

BLOCK_THREADS = 128

KERNEL_SRC = r"""
// NVRTC does not provide INFINITY without math.h, so build -inf from its bit pattern.
#define NEG_INF __int_as_float(0xff800000)

extern "C" __global__ void attn_scores(const float* __restrict__ q,
                                       const float* __restrict__ k,
                                       float* __restrict__ s,
                                       int n_heads, int n_kv, int q_len, int S, int D,
                                       int pos0, float scale, int causal) {
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / (n_heads / n_kv);
    const float* qv = q + ((long long)h * q_len + i) * D;
    float* sr = s + ((long long)h * q_len + i) * S;
    const int limit = pos0 + i;
    for (int j = threadIdx.x; j < S; j += blockDim.x) {
        if (causal && j > limit) { sr[j] = NEG_INF; continue; }
        const float* kv = k + ((long long)kvh * S + j) * D;
        float acc = 0.0f;
        for (int d = 0; d < D; ++d) acc += qv[d] * kv[d];
        sr[j] = acc * scale;
    }
}

extern "C" __global__ void attn_softmax_out(float* __restrict__ s,
                                            const float* __restrict__ v,
                                            float* __restrict__ out,
                                            int n_heads, int n_kv, int q_len, int S, int D) {
    __shared__ float red[128];
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int kvh = h / (n_heads / n_kv);
    const int tid = threadIdx.x;
    float* sr = s + ((long long)h * q_len + i) * S;

    float m = NEG_INF;
    for (int j = tid; j < S; j += blockDim.x) m = fmaxf(m, sr[j]);
    red[tid] = m;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] = fmaxf(red[tid], red[tid + st]);
        __syncthreads();
    }
    m = red[0];
    __syncthreads();

    float l = 0.0f;
    for (int j = tid; j < S; j += blockDim.x) {
        float e = (sr[j] == NEG_INF) ? 0.0f : expf(sr[j] - m);
        sr[j] = e;
        l += e;
    }
    red[tid] = l;
    __syncthreads();
    for (int st = blockDim.x / 2; st > 0; st >>= 1) {
        if (tid < st) red[tid] += red[tid + st];
        __syncthreads();
    }
    const float inv = (red[0] > 0.0f) ? (1.0f / red[0]) : 0.0f;
    __syncthreads();
    for (int j = tid; j < S; j += blockDim.x) sr[j] *= inv;
    __syncthreads();

    const float* vb = v + (long long)kvh * S * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < S; ++j) acc += sr[j] * vb[(long long)j * D + d];
        out[((long long)h * q_len + i) * D + d] = acc;
    }
}
"""


class GQAError(ValueError):
    """Raised for shape, dtype or device problems before a launch."""


def gqa_attention_reference(q: np.ndarray, k: np.ndarray, v: np.ndarray,
                            pos0: int = 0, causal: bool = True,
                            scale: float | None = None) -> np.ndarray:
    """Float64 oracle. q: (H, Q, D); k, v: (Hkv, S, D). Returns (H, Q, D)."""
    H, Q, D = q.shape
    Hkv, S, _ = k.shape
    if H % Hkv:
        raise GQAError("n_heads must be a multiple of n_kv")
    group = H // Hkv
    sc = (1.0 / np.sqrt(D)) if scale is None else scale
    out = np.zeros((H, Q, D), dtype=np.float64)
    qd, kd, vd = q.astype(np.float64), k.astype(np.float64), v.astype(np.float64)
    for h in range(H):
        kvh = h // group
        scores = (qd[h] @ kd[kvh].T) * sc                  # (Q, S)
        if causal:
            qpos = pos0 + np.arange(Q)[:, None]
            kpos = np.arange(S)[None, :]
            scores = np.where(kpos <= qpos, scores, -np.inf)
        m = scores.max(axis=1, keepdims=True)
        e = np.where(np.isneginf(scores), 0.0, np.exp(scores - m))
        denom = e.sum(axis=1, keepdims=True)
        p = np.where(denom > 0, e / np.where(denom > 0, denom, 1.0), 0.0)
        out[h] = p @ vd[kvh]
    return out


def _validate(q: Any, k: Any, v: Any, causal: bool, pos0: int) -> tuple[int, int, int, int, int]:
    import torch  # noqa: PLC0415

    for t, name in ((q, "q"), (k, "k"), (v, "v")):
        if t.dim() != 3:
            raise GQAError(f"{name} must be 3-D")
        if t.dtype != torch.float32:
            raise GQAError(f"{name} must be float32")
        if not t.is_cuda:
            raise GQAError(f"{name} must be on a CUDA device")
        if not t.is_contiguous():
            raise GQAError(f"{name} must be contiguous")
    H, Q, D = q.shape
    Hkv, S, Dk = k.shape
    if k.shape != v.shape:
        raise GQAError("k and v must have the same shape")
    if Dk != D:
        raise GQAError("head dimension of k must match q")
    if Hkv == 0 or H % Hkv:
        raise GQAError("n_heads must be a positive multiple of n_kv")
    if min(H, Q, D, S) < 1:
        raise GQAError("all dimensions must be positive")
    if causal and pos0 < 0:
        raise GQAError("pos0 must be non-negative")
    return H, Hkv, Q, S, D


def gqa_attention_cuda(q: Any, k: Any, v: Any, pos0: int = 0, causal: bool = True,
                       scale: float | None = None, device_idx: int | None = None) -> Any:
    """Run the two-kernel GQA attention on CUDA tensors. Returns a (H, Q, D) CUDA tensor."""
    import torch  # noqa: PLC0415
    from atlas.silicon.nvrtc_driver import get_driver  # noqa: PLC0415

    H, Hkv, Q, S, D = _validate(q, k, v, causal, pos0)
    if device_idx is None:
        device_idx = q.device.index or 0
    sc = (1.0 / float(np.sqrt(D))) if scale is None else float(scale)
    driver = get_driver()
    f_scores = driver.get_function(KERNEL_SRC, "attn_scores", device_idx=device_idx)
    f_out = driver.get_function(KERNEL_SRC, "attn_softmax_out", device_idx=device_idx)
    workspace = torch.empty((H, Q, S), dtype=torch.float32, device=q.device)
    out = torch.empty((H, Q, D), dtype=torch.float32, device=q.device)
    grid = (Q, H, 1)
    driver.launch(f_scores, grid=grid, block=(BLOCK_THREADS, 1, 1),
                  args=[q, k, workspace, H, Hkv, Q, S, D, int(pos0), sc, int(bool(causal))])
    driver.launch(f_out, grid=grid, block=(BLOCK_THREADS, 1, 1),
                  args=[workspace, v, out, H, Hkv, Q, S, D])
    torch.cuda.synchronize(device_idx)
    return out


def cuda_available() -> bool:
    try:
        import torch  # noqa: PLC0415
        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False
