"""Whisper ATLAS v2.0 Pure Silicon — Linear-Attention / DeltaNet / Gated-Recurrent CUDA `.cu` Kernel.

Implements single-step gated DeltaNet recurrent state update & query projection via NVRTC CUDA.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

DELTANET_CU_SRC = r"""
extern "C" __global__ void deltanet_step_f32(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int num_heads,
    int head_dim
) {
    int h = blockIdx.x;
    int col = threadIdx.x;
    if (h >= num_heads || col >= head_dim) return;

    float* S = state + (unsigned long long)h * head_dim * head_dim;
    const float* q_h = q + (unsigned long long)h * head_dim;
    const float* k_h = k + (unsigned long long)h * head_dim;
    const float* v_h = v + (unsigned long long)h * head_dim;
    float a = alpha[h];
    float b = beta[h];

    // Predict from decayed memory so alpha=0 forgets all previous state.
    float sk = 0.0f;
    for (int r = 0; r < head_dim; ++r) {
        sk += (a * S[r * head_dim + col]) * k_h[r];
    }
    float err = v_h[col] - sk;

    // Update state and compute output
    float o_val = 0.0f;
    for (int r = 0; r < head_dim; ++r) {
        float s_new = a * S[r * head_dim + col] + b * k_h[r] * err;
        S[r * head_dim + col] = s_new;
        o_val += s_new * q_h[r];
    }
    out[(unsigned long long)h * head_dim + col] = o_val;
}
"""


def deltanet_step(
    state: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """Update S'=alpha*S + beta*k*(v-(alpha*S)^T*k)^T, return S'^T*q.

    Float32 state has shape (H,D,D), Q/K/V (H,D), gates (H,). State is
    contiguous and updated in place; vector/gate inputs are snapshotted to
    permit noncontiguous views and aliases of state. CUDA uses the caller's
    device and current stream. CPU uses the same recurrence. Inference only.
    """
    tensors = (state, q, k, v, alpha, beta)
    if any(not isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("DeltaNet inputs must be torch.Tensor instances")
    if any(value.dtype != torch.float32 or value.device != state.device for value in tensors):
        raise ValueError("DeltaNet inputs must share float32 dtype and device")
    if state.device.type not in ("cpu", "cuda") or q.ndim != 2:
        raise ValueError("DeltaNet requires CPU/CUDA tensors and two-dimensional Q")
    num_heads, head_dim = q.shape
    if (not 1 <= head_dim <= 1024 or num_heads > 2**31 - 1
            or state.shape != (num_heads, head_dim, head_dim) or not state.is_contiguous()
            or k.shape != q.shape or v.shape != q.shape
            or alpha.shape != (num_heads,) or beta.shape != (num_heads,)):
        raise ValueError("invalid DeltaNet shapes/contiguous state or head dimension outside 1..1024")
    if any(value.requires_grad for value in tensors):
        raise ValueError("DeltaNet is inference-only; detach inputs explicitly")
    out = torch.empty((num_heads, head_dim), device=q.device, dtype=torch.float32)
    if num_heads == 0:
        return out
    q, k, v, alpha, beta = (value.clone(memory_format=torch.contiguous_format)
                            for value in (q, k, v, alpha, beta))
    if not state.is_cuda:
        for h in range(num_heads):
            decayed = alpha[h] * state[h]
            sk = decayed.t() @ k[h]
            err = v[h] - sk
            state[h] = decayed + beta[h] * torch.outer(k[h], err)
            out[h] = state[h].t() @ q[h]
        return out

    with torch.cuda.device(state.device):
        drv = get_driver()
        fn = drv.get_function(DELTANET_CU_SRC, "deltanet_step_f32", device_idx=state.device.index)
        stream = torch.cuda.current_stream(state.device)
        drv.launch(fn, (num_heads, 1, 1), (head_dim, 1, 1),
                   [state, q, k, v, alpha, beta, out, ctypes.c_int(num_heads), ctypes.c_int(head_dim)],
                   stream_ptr=stream.cuda_stream)
        for value in (state, q, k, v, alpha, beta):
            value.record_stream(stream)
    return out
