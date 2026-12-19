"""Whisper ATLAS v2.0 Pure Silicon — Unified Quantized Linear Dispatcher.

Routes `quant_linear(x, qweight, qtype, out_features, in_features)` to the native
NVRTC CUDA kernel for each GGUF quantization type with zero llama.cpp dependency.
"""
from __future__ import annotations

import torch

from atlas.silicon.kernels.q8_0_cu import gemv_q8_0_f32
from atlas.silicon.kernels.q4_0_cu import gemv_q4_0_f32
from atlas.silicon.kernels.q4_1_q5_0_cu import gemv_q4_1_f32, gemv_q5_0_f32
from atlas.silicon.kernels.q4_k_cu import gemv_q4_k_f32
from atlas.silicon.kernels.q5_k_cu import gemv_q5_k_f32
from atlas.silicon.kernels.q6_k_cu import gemv_q6_k_f32
from atlas.silicon.kernels.q3_k_cu import gemv_q3_k_f32
from atlas.silicon.kernels.q2_k_cu import gemv_q2_k_f32
from atlas.silicon.kernels.iq4_nl_cu import gemv_iq4_nl_f32
from atlas.silicon.kernels.bf16_gemv_cu import gemv_bf16_f32, gemv_fp16_f32

_DISPATCH = {
    "q8_0": gemv_q8_0_f32,
    "q4_0": gemv_q4_0_f32,
    "q4_1": gemv_q4_1_f32,
    "q5_0": gemv_q5_0_f32,
    "q4_k": gemv_q4_k_f32,
    "q5_k": gemv_q5_k_f32,
    "q6_k": gemv_q6_k_f32,
    "q3_k": gemv_q3_k_f32,
    "q2_k": gemv_q2_k_f32,
    "iq4_nl": gemv_iq4_nl_f32,
}


def quant_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qtype: str,
    out_features: int | None = None,
    in_features: int | None = None,
) -> torch.Tensor:
    """Dispatch quantized linear projection `qweight @ x` by `qtype`."""
    qt = qtype.lower()
    if qt == "bf16":
        return gemv_bf16_f32(qweight, x)
    if qt in ("fp16", "f16"):
        return gemv_fp16_f32(qweight, x)
    if qt not in _DISPATCH:
        raise ValueError(f"Unsupported qtype: {qtype}")
    if out_features is None or in_features is None:
        raise ValueError(f"out_features and in_features are required for quantized type {qtype}")
    return _DISPATCH[qt](qweight, x, out_features, in_features)
