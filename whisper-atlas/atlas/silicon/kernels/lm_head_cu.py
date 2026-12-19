"""Whisper ATLAS v2.0 Pure Silicon — Fused LM-Head Quantized Vocab Projection + Top-K Pre-Filter.

Projects hidden state `x` through quantized Q8_0 LM-Head weights via NVRTC CUDA kernel
and returns `(logits, topk_values, topk_indices)`.
"""
from __future__ import annotations

import torch

from atlas.silicon.kernels.q8_0_cu import gemv_q8_0_f32


def lm_head_project_topk(
    w_q8_0: torch.Tensor,
    x: torch.Tensor,
    vocab_size: int,
    hidden_dim: int,
    top_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute quantized LM-head logits and return `(logits, topk_vals, topk_idx)`."""
    logits = gemv_q8_0_f32(w_q8_0, x, vocab_size, hidden_dim)
    k = min(top_k, vocab_size)
    topk_vals, topk_idx = torch.topk(logits, k=k, dim=-1)
    return logits, topk_vals, topk_idx
