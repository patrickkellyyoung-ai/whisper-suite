"""Mixtral / Llama-MoE 8-expert SwiGLU block adapter."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUExpert(nn.Module):
    """Single SwiGLU FFN expert."""

    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w2 = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MixtralMoEBlock(nn.Module):
    """8-expert Mixtral/Llama MoE sparse routing block."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(hidden_dim, intermediate_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x_flat = x.reshape(-1, self.hidden_dim)
        logits = self.gate(x_flat)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        out = torch.zeros_like(x_flat)
        for k_idx in range(self.top_k):
            e_ids = topk_idx[:, k_idx]
            w_k = weights[:, k_idx].unsqueeze(-1)
            for eid in torch.unique(e_ids).tolist():
                mask = e_ids == eid
                out[mask] += w_k[mask] * self.experts[eid](x_flat[mask])

        return out.reshape(orig_shape)
