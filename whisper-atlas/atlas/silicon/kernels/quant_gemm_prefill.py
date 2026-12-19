"""Whisper ATLAS v2.0 Pure Silicon — Batched Prefill GEMM (Q4_K/Q6_K/IQ4_XS -> FP16 Tensor Core).

Dequantizes quantized GGUF weights via NVRTC CUDA kernels and dispatches batched FP16 GEMM.
"""
from __future__ import annotations

import torch

from atlas.silicon.kernels.q4_k_cu import dequantize_q4_k
from atlas.silicon.kernels.q6_k_cu import dequantize_q6_k


def prefill_gemm_quant(
    raw_weights: torch.Tensor,
    x: torch.Tensor,
    out_features: int,
    in_features: int,
    quant_type: str = "q4_k",
) -> torch.Tensor:
    """Batched prefill GEMM: dequantize `raw_weights` to FP16 and compute `x @ W.T`."""
    qt = quant_type.lower()
    num_blocks = out_features * (in_features // 256)
    if qt == "q4_k":
        w_f32 = dequantize_q4_k(raw_weights, num_blocks).view(out_features, in_features)
    elif qt == "q6_k":
        w_f32 = dequantize_q6_k(raw_weights, num_blocks).view(out_features, in_features)
    else:
        raise ValueError(f"Unsupported quant_type for prefill GEMM: {quant_type}")

    w_fp16 = w_f32.to(torch.float16)
    x_fp16 = x.to(torch.float16)
    return torch.matmul(x_fp16, w_fp16.t()).to(torch.float32)
