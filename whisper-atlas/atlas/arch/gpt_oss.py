"""GPT-OSS MoE architecture plugin (gpt-oss-20b): 32-expert MoE + attention sink/sliding window + YaRN RoPE."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.moe.llama_moe import MixtralMoEBlock


def apply_yarn_rope(
    x: torch.Tensor,
    base: float = 10000.0,
    yarn_scale: float = 1.0,
) -> torch.Tensor:
    """Apply YaRN-scaled Rotary Position Embedding to (bsz, seq_len, dim)."""
    _, seq_len, dim = x.shape
    half = dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / dim))
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32) / yarn_scale
    freqs = torch.outer(pos, inv_freq)
    cos = freqs.cos().unsqueeze(0)
    sin = freqs.sin().unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class GPTOSSMoEBlock(nn.Module):
    """GPT-OSS block with YaRN RoPE, attention sink + sliding window, and 32-expert MoE."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int = 32,
        top_k: int = 4,
        sink_tokens: int = 2,
        sliding_window: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.sink_tokens = sink_tokens
        self.sliding_window = sliding_window

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.moe = MixtralMoEBlock(hidden_dim, intermediate_dim, num_experts=num_experts, top_k=top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape
        q = apply_yarn_rope(self.q_proj(x), yarn_scale=2.0)
        k = apply_yarn_rope(self.k_proj(x), yarn_scale=2.0)
        v = self.v_proj(x)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        causal = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool))
        window = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=-(self.sliding_window - 1),
        )
        sink = torch.zeros(seq_len, seq_len, device=x.device, dtype=torch.bool)
        sink[:, : self.sink_tokens] = True
        allowed = causal & (window | sink)

        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        h = x + self.o_proj(attn)
        return h + self.moe(h)


class GPTOSSModel(nn.Module):
    """Synthetic GPT-OSS 32-expert MoE model."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_dim: int = 32,
        intermediate_dim: int = 64,
        num_layers: int = 2,
        num_experts: int = 32,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                GPTOSSMoEBlock(hidden_dim, intermediate_dim, num_experts=num_experts, top_k=top_k)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)
