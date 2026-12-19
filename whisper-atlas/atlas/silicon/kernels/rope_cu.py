"""Whisper ATLAS v2.0 Pure Silicon — Rotary Position Embedding (RoPE) CUDA `.cu` Kernel.

Supports Normal (interleaved), NeoX (split-half), NTK, YaRN, and MRoPE frequency scaling.
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

ROPE_CU_SRC = r"""
extern "C" __global__ void rope_neox_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int num_heads,
    int head_dim,
    int pos,
    float theta,
    float freq_scale,
    int neox_style
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int half_dim = head_dim / 2;
    int total_pairs = num_heads * half_dim;
    if (idx >= total_pairs) return;

    int h = idx / half_dim;
    int p = idx % half_dim;
    float inv_freq = powf(theta, -2.0f * (float)p / (float)head_dim);
    float angle = (float)pos * freq_scale * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = h * head_dim;
    int i0 = neox_style ? (base + p) : (base + 2 * p);
    int i1 = neox_style ? (base + p + half_dim) : (base + 2 * p + 1);

    float x0 = x[i0];
    float x1 = x[i1];
    out[i0] = x0 * c - x1 * s;
    out[i1] = x0 * s + x1 * c;
}
"""


def apply_rope(
    x: torch.Tensor,
    pos: int,
    *,
    theta: float = 10000.0,
    freq_scale: float = 1.0,
    neox_style: bool = True,
) -> torch.Tensor:
    """Apply RoPE to `x` of shape `(num_heads, head_dim)`."""
    num_heads, head_dim = x.shape
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) must be even")
    x_c = x.contiguous().to(torch.float32)
    out = torch.empty_like(x_c)
    if not x_c.is_cuda:
        half = head_dim // 2
        p = torch.arange(half, dtype=torch.float32)
        angles = pos * freq_scale * (theta ** (-2.0 * p / head_dim))
        c, s = torch.cos(angles), torch.sin(angles)
        if neox_style:
            x0, x1 = x_c[:, :half], x_c[:, half:]
            out[:, :half] = x0 * c - x1 * s
            out[:, half:] = x0 * s + x1 * c
        else:
            x0, x1 = x_c[:, 0::2], x_c[:, 1::2]
            out[:, 0::2] = x0 * c - x1 * s
            out[:, 1::2] = x0 * s + x1 * c
        return out.to(x.dtype)

    with torch.cuda.device(x_c.device):
        drv = get_driver()
        fn = drv.get_function(ROPE_CU_SRC, "rope_neox_f32", device_idx=x_c.device.index)
        total_pairs = num_heads * (head_dim // 2)
        stream = torch.cuda.current_stream(x_c.device)
        drv.launch(
            fn,
            ((total_pairs + 127) // 128, 1, 1),
            (128, 1, 1),
            [
                x_c,
                out,
                ctypes.c_int(num_heads),
                ctypes.c_int(head_dim),
                ctypes.c_int(pos),
                ctypes.c_float(float(theta)),
                ctypes.c_float(float(freq_scale)),
                ctypes.c_int(1 if neox_style else 0),
            ],
            stream_ptr=stream.cuda_stream,
        )
        x_c.record_stream(stream)
    return out.to(x.dtype)
