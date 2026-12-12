"""Qwen2 dense (QKV biases) and Qwen2-MoE (routed + shared expert) GGUF architecture plugin."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.moe.llama_moe import MixtralMoEBlock, SwiGLUExpert


class Qwen2DenseBlock(nn.Module):
    """Qwen2 dense Transformer block with QKV biases."""

    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.mlp = SwiGLUExpert(hidden_dim, intermediate_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        seq_len = x.shape[-2]
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        h = x + self.o_proj(attn)
        return h + self.mlp(h)


class Qwen2MoEBlock(nn.Module):
    """Qwen2-MoE block combining routed experts and a gated shared expert."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        shared_intermediate_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.routed = MixtralMoEBlock(hidden_dim, intermediate_dim, num_experts=num_experts, top_k=top_k)
        self.shared_expert = SwiGLUExpert(hidden_dim, shared_intermediate_dim)
        self.shared_expert_gate = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        routed_out = self.routed(x)
        shared_gate = torch.sigmoid(self.shared_expert_gate(x))
        shared_out = shared_gate * self.shared_expert(x)
        return routed_out + shared_out
