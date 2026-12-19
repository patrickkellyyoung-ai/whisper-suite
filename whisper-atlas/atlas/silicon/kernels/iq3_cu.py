"""Whisper ATLAS v2.0 Pure Silicon — IQ3_XXS / IQ3_S Grid Dequantize CUDA `.cu` Kernel.

GGML IQ3_XXS (98 bytes / 256 weights) and IQ3_S (110 bytes / 256 weights):
- IQ3_XXS: fp16 d (2B), qs (64B), scales_and_signs (32B) -> d * grid_value * sign
- IQ3_S: fp16 d (2B), qs (64B), qh (8B), signs (32B), scales (4B) -> d * grid_value * sign

Weights remain in GGML-packed super-block format throughout execution.
"""

from __future__ import annotations

import ctypes
import torch

from atlas.silicon.nvrtc_driver import get_driver

IQ3_XXS_BLOCK_BYTES = 98
IQ3_S_BLOCK_BYTES = 110
BLOCK_SIZE = 256

IQ3_XXS_CU_SRC = r"""
__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = (h & 0x8000u) << 16;
    unsigned int exp = (h & 0x7C00u) >> 10;
    unsigned int mant = (h & 0x03FFu);
    unsigned int f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    return __int_as_float((int)f);
}

__device__ __forceinline__ float iq3_xxs_grid_value(unsigned int idx) {
    // IQ3 grid: values in {-1, -1/3, 1/3, 1} mapped from 2-bit index
    static const float grid[4] = {-1.0f, -1.0f/3.0f, 1.0f/3.0f, 1.0f};
    return grid[idx & 3u];
}

extern "C" __global__ void dequantize_iq3_xxs_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 98;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const unsigned char* qs = blk + 2;
    const unsigned char* scales_and_signs = blk + 66;
    float* dst = out + b * 256;
    int y_idx = 0;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        unsigned int aux32 =
            (unsigned int)scales_and_signs[ib32 * 4] |
            ((unsigned int)scales_and_signs[ib32 * 4 + 1] << 8) |
            ((unsigned int)scales_and_signs[ib32 * 4 + 2] << 16) |
            ((unsigned int)scales_and_signs[ib32 * 4 + 3] << 24);
        float db = d * (0.5f + ((aux32 >> 28) & 0xFu) * 0.5f);
        for (int l = 0; l < 4; ++l) {
            unsigned int g1_idx = qs[ib32 * 8 + 2 * l] & 0x0Fu;
            unsigned int g2_idx = qs[ib32 * 8 + 2 * l + 1] & 0x0Fu;
            unsigned int sign_bits = ((aux32 >> (7 * l)) & 0x7Fu);
            for (int j = 0; j < 4; ++j) {
                float s1 = ((sign_bits >> j) & 1u) ? -1.0f : 1.0f;
                dst[y_idx] = db * iq3_xxs_grid_value(g1_idx) * s1;
                y_idx++;
            }
            for (int j = 0; j < 4; ++j) {
                float s2 = ((sign_bits >> (j + 3)) & 1u) ? -1.0f : 1.0f;
                dst[y_idx] = db * iq3_xxs_grid_value(g2_idx) * s2;
                y_idx++;
            }
        }
    }
}

extern "C" __global__ void gemv_iq3_xxs_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    // Identical math to dequantize_iq3_xxs_f32, accumulated against x.
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 98;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 98;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char* qs = blk + 2;
        const unsigned char* scales_and_signs = blk + 66;
        const float* x_blk = x + b * 256;
        int x_idx = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            unsigned int aux32 =
                (unsigned int)scales_and_signs[ib32 * 4] |
                ((unsigned int)scales_and_signs[ib32 * 4 + 1] << 8) |
                ((unsigned int)scales_and_signs[ib32 * 4 + 2] << 16) |
                ((unsigned int)scales_and_signs[ib32 * 4 + 3] << 24);
            float db = d * (0.5f + ((aux32 >> 28) & 0xFu) * 0.5f);
            for (int l = 0; l < 4; ++l) {
                unsigned int g1_idx = qs[ib32 * 8 + 2 * l] & 0x0Fu;
                unsigned int g2_idx = qs[ib32 * 8 + 2 * l + 1] & 0x0Fu;
                unsigned int sign_bits = ((aux32 >> (7 * l)) & 0x7Fu);
                for (int j = 0; j < 4; ++j) {
                    float s1 = ((sign_bits >> j) & 1u) ? -1.0f : 1.0f;
                    acc += db * iq3_xxs_grid_value(g1_idx) * s1 * x_blk[x_idx++];
                }
                for (int j = 0; j < 4; ++j) {
                    float s2 = ((sign_bits >> (j + 3)) & 1u) ? -1.0f : 1.0f;
                    acc += db * iq3_xxs_grid_value(g2_idx) * s2 * x_blk[x_idx++];
                }
            }
        }
    }
    y[row] = acc;
}

extern "C" __global__ void dequantize_iq3_s_f32(
    const unsigned char* __restrict__ raw_blocks,
    float* __restrict__ out,
    int num_blocks
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= num_blocks) return;
    const unsigned char* blk = raw_blocks + b * 110;
    float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
    const unsigned char* qs = blk + 2;
    const unsigned char* qh = blk + 66;
    const unsigned char* signs = blk + 74;
    const unsigned char* scales = blk + 106;
    float* dst = out + b * 256;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        unsigned int sc4 = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0Fu;
        float db = d * (1.0f + 2.0f * (float)sc4);
        unsigned int qh_byte = qh[ib32];
        for (int l = 0; l < 4; ++l) {
            unsigned int idx0 = (unsigned int)qs[ib32 * 8 + 2 * l] |
                                 (((qh_byte >> (2 * l)) & 1u) << 8);
            unsigned int idx1 = (unsigned int)qs[ib32 * 8 + 2 * l + 1] |
                                 (((qh_byte >> (2 * l + 1)) & 1u) << 8);
            unsigned int sb = signs[ib32 * 4 + l];
            for (int j = 0; j < 4; ++j) {
                float g0 = (float)(((idx0 >> (2 * j)) & 3u) * 2u + 1u);
                float g1 = (float)(((idx1 >> (2 * j)) & 3u) * 2u + 1u);
                float s0 = ((sb >> j) & 1u) ? -1.0f : 1.0f;
                float s1 = ((sb >> (j + 4)) & 1u) ? -1.0f : 1.0f;
                dst[ib32 * 32 + l * 8 + j] = db * g0 * s0;
                dst[ib32 * 32 + l * 8 + 4 + j] = db * g1 * s1;
            }
        }
    }
}

extern "C" __global__ void gemv_iq3_s_f32(
    const unsigned char* __restrict__ raw_weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int out_features,
    int blocks_per_row
) {
    // Identical math to dequantize_iq3_s_f32, accumulated against x.
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= out_features) return;
    float acc = 0.0f;
    const unsigned char* row_ptr = raw_weights + row * blocks_per_row * 110;
    for (int b = 0; b < blocks_per_row; ++b) {
        const unsigned char* blk = row_ptr + b * 110;
        float d = fp16_to_f32((unsigned short)blk[0] | ((unsigned short)blk[1] << 8));
        const unsigned char* qs = blk + 2;
        const unsigned char* qh = blk + 66;
        const unsigned char* signs = blk + 74;
        const unsigned char* scales = blk + 106;
        const float* x_blk = x + b * 256;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            unsigned int sc4 = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0Fu;
            float db = d * (1.0f + 2.0f * (float)sc4);
            unsigned int qh_byte = qh[ib32];
            for (int l = 0; l < 4; ++l) {
                unsigned int idx0 = (unsigned int)qs[ib32 * 8 + 2 * l] |
                                     (((qh_byte >> (2 * l)) & 1u) << 8);
                unsigned int idx1 = (unsigned int)qs[ib32 * 8 + 2 * l + 1] |
                                     (((qh_byte >> (2 * l + 1)) & 1u) << 8);
                unsigned int sb = signs[ib32 * 4 + l];
                for (int j = 0; j < 4; ++j) {
                    float g0 = (float)(((idx0 >> (2 * j)) & 3u) * 2u + 1u);
                    float g1 = (float)(((idx1 >> (2 * j)) & 3u) * 2u + 1u);
                    float s0 = ((sb >> j) & 1u) ? -1.0f : 1.0f;
                    float s1 = ((sb >> (j + 4)) & 1u) ? -1.0f : 1.0f;
                    acc += db * g0 * s0 * x_blk[ib32 * 32 + l * 8 + j];
                    acc += db * g1 * s1 * x_blk[ib32 * 32 + l * 8 + 4 + j];
                }
            }
        }
    }
    y[row] = acc;
}
"""


def dequantize_iq3_xxs(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, IQ3_XXS_BLOCK_BYTES)[:num_blocks]
        # Read d as f16 from bytes 0-1 (bitcast via view, not value cast)
        d = u8[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [num_blocks, 1]
        d = d.reshape(-1)
        qs = u8[:, 2:66]
        scales_and_signs = u8[:, 66:]
        out = torch.empty(num_blocks * BLOCK_SIZE, dtype=torch.float32)
        
        for b in range(num_blocks):
            d_b = d[b].item()
            y_idx = 0  # relative to this block; dst index adds b * BLOCK_SIZE below
            for ib32 in range(8):
                aux32_bytes = scales_and_signs[b, ib32 * 4 : ib32 * 4 + 4]
                aux32 = int.from_bytes(aux32_bytes.numpy().tobytes(), 'little', signed=False)
                db = d_b * (0.5 + ((aux32 >> 28) & 0xF) * 0.5)
                for l in range(4):
                    g1_idx = qs[b, ib32 * 8 + 2 * l] & 0x0F
                    g2_idx = qs[b, ib32 * 8 + 2 * l + 1] & 0x0F
                    sign_bits = (aux32 >> (7 * l)) & 0x7F
                    for j in range(4):
                        s1 = -1.0 if (sign_bits >> j) & 1 else 1.0
                        g1_val = float(g1_idx)
                        # grid: {-1, -1/3, 1/3, 1} mapped from 2-bit index
                        grid_val = [-1.0, -1.0/3.0, 1.0/3.0, 1.0][g1_idx & 3]
                        out[b * BLOCK_SIZE + y_idx] = db * grid_val * (-1.0 if (sign_bits >> j) & 1 else 1.0)
                        y_idx += 1
                    for j in range(4):
                        s2 = -1.0 if (sign_bits >> (j + 3)) & 1 else 1.0
                        grid_val = [-1.0, -1.0/3.0, 1.0/3.0, 1.0][g2_idx & 3]
                        out[b * BLOCK_SIZE + y_idx] = db * grid_val * (-1.0 if (sign_bits >> (j + 3)) & 1 else 1.0)
                        y_idx += 1
        return out.reshape(-1)
    
    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ3_XXS_CU_SRC, "dequantize_iq3_xxs_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_iq3_xxs_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    blocks_per_row = in_features // BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_iq3_xxs(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ3_XXS_CU_SRC, "gemv_iq3_xxs_f32")
    drv.launch(fn, ((out_features + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)])
    return y


def dequantize_iq3_s(raw_blocks: torch.Tensor, num_blocks: int) -> torch.Tensor:
    """IQ3_S dequantize (110B blocks): CUDA kernel on CUDA tensors, CPU mirror otherwise.

    Layout mirrors atlas.backends.cuda_iq23: d f16, qs[64], qh[8],
    signs[32], scales[4]; per 32-block db = d*(1+2*sc4), values
    db * ((idx2bit*2+1) * sign) with idx high bits from qh.
    """
    if not raw_blocks.is_cuda:
        u8 = raw_blocks.contiguous().view(-1, IQ3_S_BLOCK_BYTES)[:num_blocks]
        d = u8[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        qs = u8[:, 2:66]
        qh = u8[:, 66:74]
        signs = u8[:, 74:106]
        scales = u8[:, 106:110]
        out = torch.empty(num_blocks * BLOCK_SIZE, dtype=torch.float32)
        for b in range(num_blocks):
            d_b = float(d[b].item())
            for ib32 in range(8):
                sc4 = int((int(scales[b, ib32 // 2].item()) >> (4 * (ib32 % 2))) & 0x0F)
                db = d_b * (1.0 + 2.0 * sc4)
                qh_byte = int(qh[b, ib32].item())
                for l in range(4):
                    idx0 = int(qs[b, ib32 * 8 + 2 * l].item()) | (((qh_byte >> (2 * l)) & 1) << 8)
                    idx1 = int(qs[b, ib32 * 8 + 2 * l + 1].item()) | (((qh_byte >> (2 * l + 1)) & 1) << 8)
                    sb = int(signs[b, ib32 * 4 + l].item())
                    for j in range(4):
                        g0 = float(((idx0 >> (2 * j)) & 3) * 2 + 1)
                        g1 = float(((idx1 >> (2 * j)) & 3) * 2 + 1)
                        s0 = -1.0 if (sb >> j) & 1 else 1.0
                        s1 = -1.0 if (sb >> (j + 4)) & 1 else 1.0
                        out[b * BLOCK_SIZE + ib32 * 32 + l * 8 + j] = db * g0 * s0
                        out[b * BLOCK_SIZE + ib32 * 32 + l * 8 + 4 + j] = db * g1 * s1
        return out.reshape(-1)

    raw_c = raw_blocks.contiguous()
    out = torch.empty(num_blocks * BLOCK_SIZE, device=raw_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ3_XXS_CU_SRC, "dequantize_iq3_s_f32")
    drv.launch(fn, ((num_blocks + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(out.data_ptr()), ctypes.c_int(num_blocks)])
    return out


def gemv_iq3_s_f32(raw_weights: torch.Tensor, x: torch.Tensor, out_features: int, in_features: int) -> torch.Tensor:
    blocks_per_row = in_features // BLOCK_SIZE
    if not raw_weights.is_cuda or not x.is_cuda:
        w = dequantize_iq3_s(raw_weights.cpu(), out_features * blocks_per_row).view(out_features, in_features)
        return torch.mv(w, x.cpu().to(torch.float32)).to(x.device)
    raw_c = raw_weights.contiguous()
    x_c = x.contiguous().to(torch.float32)
    y = torch.empty(out_features, device=x_c.device, dtype=torch.float32)
    drv = get_driver()
    fn = drv.get_function(IQ3_XXS_CU_SRC, "gemv_iq3_s_f32")
    drv.launch(fn, ((out_features + 127) // 128, 1, 1), (128, 1, 1), [ctypes.c_void_p(raw_c.data_ptr()), ctypes.c_void_p(x_c.data_ptr()), ctypes.c_void_p(y.data_ptr()), ctypes.c_int(out_features), ctypes.c_int(blocks_per_row)])
    return y
