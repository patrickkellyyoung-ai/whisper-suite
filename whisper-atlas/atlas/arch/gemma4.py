"""Gemma-4 MoE architecture plugin (gemma-4-26B-A4B)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Gemma4RMSNorm(nn.Module):
    """Gemma-4 (1 + weight) RMSNorm."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        normed = x * torch.rsqrt(var + self.eps)
        return normed * (1.0 + self.weight)


class GeGLUExpert(nn.Module):
    """Single GeGLU FFN expert."""

    def __init__(self, hidden_dim: int, intermediate_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.w2 = nn.Linear(intermediate_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x), approximate="tanh") * self.w3(x))


class Gemma4MoEBlock(nn.Module):
    """Gemma-4 block with (1+w) RMSNorm, sliding/global attention, and 128-expert GeGLU MoE."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int = 128,
        top_k: int = 4,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.sliding_window = sliding_window

        self.attn_norm = Gemma4RMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.ffn_norm = Gemma4RMSNorm(hidden_dim)
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [GeGLUExpert(hidden_dim, intermediate_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.attn_norm(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)

        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        if self.sliding_window is not None:
            too_old = torch.tril(
                torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                diagonal=-self.sliding_window,
            )
            mask = mask | too_old
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        x = x + self.o_proj(attn)

        h2 = self.ffn_norm(x).reshape(-1, self.hidden_dim)
        logits = self.gate(h2)
        topk_vals, topk_idx = torch.topk(logits, self.top_k, dim=-1)
        weights = F.softmax(topk_vals, dim=-1)

        moe_out = torch.zeros_like(h2)
        for k_i in range(self.top_k):
            e_ids = topk_idx[:, k_i]
            w_k = weights[:, k_i].unsqueeze(-1)
            for eid in torch.unique(e_ids).tolist():
                m = e_ids == eid
                moe_out[m] += w_k[m] * self.experts[eid](h2[m])

        return x + moe_out.reshape(bsz, seq_len, self.hidden_dim)


class Gemma4MoEModel(nn.Module):
    """Synthetic Gemma-4 MoE model with sqrt(d) embedding scaling."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_dim: int = 32,
        intermediate_dim: int = 64,
        num_layers: int = 2,
        num_experts: int = 128,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                Gemma4MoEBlock(
                    hidden_dim,
                    intermediate_dim,
                    num_experts=num_experts,
                    top_k=top_k,
                    sliding_window=4 if (i % 2 == 0) else None,
                )
                for i in range(num_layers)
            ]
        )
        self.norm = Gemma4RMSNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids) * math.sqrt(self.hidden_dim)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(self.norm(h))
