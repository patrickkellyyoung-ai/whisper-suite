"""Mellum2 MoE architecture plugin (Mellum2-12B-A2.5B) with GGUF blk.* mapping."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.moe.llama_moe import MixtralMoEBlock


def mellum_gguf_tensor_map(layer_idx: int) -> dict[str, str]:
    """Return GGUF blk.* tensor name mapping for Mellum2 layer `layer_idx`."""
    prefix = f"blk.{layer_idx}"
    return {
        "attn_q": f"{prefix}.attn_q.weight",
        "attn_k": f"{prefix}.attn_k.weight",
        "attn_v": f"{prefix}.attn_v.weight",
        "attn_o": f"{prefix}.attn_output.weight",
        "ffn_gate_inp": f"{prefix}.ffn_gate_inp.weight",
        "ffn_gate_exps": f"{prefix}.ffn_gate_exps.weight",
        "ffn_up_exps": f"{prefix}.ffn_up_exps.weight",
        "ffn_down_exps": f"{prefix}.ffn_down_exps.weight",
    }


class Mellum2MoEBlock(nn.Module):
    """Mellum2 64-expert MoE Transformer block."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_experts: int = 64,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.moe = MixtralMoEBlock(hidden_dim, intermediate_dim, num_experts=num_experts, top_k=top_k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, seq_len, _ = x.shape
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.hidden_dim)
        mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = torch.matmul(F.softmax(scores, dim=-1), v)
        h = x + self.o_proj(attn)
        return h + self.moe(h)


class Mellum2Model(nn.Module):
    """Synthetic Mellum2 64-expert MoE model."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_dim: int = 32,
        intermediate_dim: int = 64,
        num_layers: int = 2,
        num_experts: int = 64,
        top_k: int = 4,
    ) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim)
        self.layers = nn.ModuleList(
            [
                Mellum2MoEBlock(hidden_dim, intermediate_dim, num_experts=num_experts, top_k=top_k)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.embed_tokens(input_ids)
        for layer in self.layers:
            h = layer(h)
        return self.lm_head(h)
