"""Whisper ATLAS v2.0 Pure Silicon — On-the-Fly Activation Quantization (F32 -> Q8_1) for DP4A.

GGUF Q8_1 block layout (36 bytes per 32 floats):
  - bytes [0..2): fp16 `d`
  - bytes [2..4): fp16 `s` (sum of quantized block * d)
  - bytes [4..36): 32 signed int8 values `qs[0..31]`
"""
from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

Q8_1_BLOCK_SIZE = 32
Q8_1_BYTES_PER_BLOCK = 36

Q8_1_CU_SRC = r"""
__device__ __forceinline__ unsigned short f32_to_fp16(float val) {
    unsigned int x = __float_as_int(val);
    unsigned int sign = (x >> 16) & 0x8000u;
    int exp = ((x >> 23) & 0xFFu) - 127 + 15;
    unsigned int mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return (unsigned short)sign;
    if (exp >= 31) return (unsigned short)(sign | 0x7C00u);
    return (unsigned short)(sign | ((unsigned int)exp << 10) | mant);
}

extern "C" __global__ void quantize_f32_to_q8_1(
    const float* __restrict__ x,
    unsigned char* __restrict__ out_blocks,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const float* src = x + b * 32;
    unsigned char* dst = out_blocks + b * 36;

    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        float v = src[i];
        float av = v < 0.0f ? -v : v;
        if (av > amax) amax = av;
    }
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    float sum_q = 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = (int)roundf(src[i] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        dst[4 + i] = (unsigned char)((signed char)q);
        sum_q += (float)q;
    }
    unsigned short d_h = f32_to_fp16(d);
    unsigned short s_h = f32_to_fp16(d * sum_q);
    dst[0] = (unsigned char)(d_h & 0xFFu);
    dst[1] = (unsigned char)(d_h >> 8);
    dst[2] = (unsigned char)(s_h & 0xFFu);
    dst[3] = (unsigned char)(s_h >> 8);
}
"""


def quantize_f32_to_q8_1(x: torch.Tensor) -> torch.Tensor:
    """Quantize a 1D/2D float32 tensor (last dim multiple of 32) into Q8_1 blocks."""
    n = x.numel()
    if n % Q8_1_BLOCK_SIZE != 0:
        raise ValueError(f"Element count ({n}) must be a multiple of 32")
    num_blocks = n // Q8_1_BLOCK_SIZE
    if not x.is_cuda:
        xb = x.contiguous().view(num_blocks, Q8_1_BLOCK_SIZE).to(torch.float32)
        amax = xb.abs().amax(dim=1, keepdim=True)
        d = (amax / 127.0).clamp(min=0.0)
        id_ = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
        qs = torch.round(xb * id_).clamp(-127, 127).to(torch.int8)
        s = (d * qs.to(torch.float32).sum(dim=1, keepdim=True)).to(torch.float16)
        d_u8 = d.to(torch.float16).view(torch.uint8).view(num_blocks, 2)
        s_u8 = s.view(torch.uint8).view(num_blocks, 2)
        return torch.cat([d_u8, s_u8, qs.view(torch.uint8)], dim=1).contiguous()

    x_c = x.contiguous().to(torch.float32)
    out = torch.empty((num_blocks, Q8_1_BYTES_PER_BLOCK), device=x_c.device, dtype=torch.uint8)
    drv = get_driver()
    fn = drv.get_function(Q8_1_CU_SRC, "quantize_f32_to_q8_1")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out
