"""ATLAS-389: DeepSeek-V2-Lite architecture plugin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F


@dataclass
class DeepSeekV2Config:
    hidden_size: int = 16
    kv_lora_rank: int = 8
    n_heads: int = 2
    head_dim: int = 8
    n_layers: int = 2
    first_k_dense_replace: int = 1
    n_experts: int = 64
    top_k: int = 6
    rms_norm_eps: float = 1e-5


class DeepSeekV2LitePlugin:
    """Combines DeepSeek MLA attention, dense first-layer handling, and 64-expert grouped MoE."""

    def __init__(self, cfg: DeepSeekV2Config, tensors: Dict[str, torch.Tensor]) -> None:
        self.cfg = cfg
        self.tensors = tensors

    def _mla_attention(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{layer_idx}"
        q = torch.matmul(x, self.tensors[f"{p}.attn_q.weight"].t())
        c_kv = torch.matmul(x, self.tensors[f"{p}.attn_kv_a_mqa.weight"].t())  # [T, kv_lora_rank]
        kv = torch.matmul(c_kv, self.tensors[f"{p}.attn_kv_b.weight"].t())    # [T, 2 * H]
        k, v = kv.chunk(2, dim=-1)
        scale = 1.0 / (self.cfg.head_dim ** 0.5)
        scores = torch.matmul(q, k.t()) * scale
        t_len = x.shape[0]
        mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=x.device), diagonal=1)
        probs = torch.softmax(scores + mask, dim=-1)
        attn = torch.matmul(probs, v)
        return torch.matmul(attn, self.tensors[f"{p}.attn_output.weight"].t())

    def forward_layer(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{layer_idx}"
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h = x * rms * self.tensors[f"{p}.attn_norm.weight"]
        x = x + self._mla_attention(layer_idx, h)

        rms2 = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h2 = x * rms2 * self.tensors[f"{p}.ffn_norm.weight"]

        if layer_idx < self.cfg.first_k_dense_replace:
            g = F.silu(torch.matmul(h2, self.tensors[f"{p}.ffn_gate.weight"].t()))
            u = torch.matmul(h2, self.tensors[f"{p}.ffn_up.weight"].t())
            return x + torch.matmul(g * u, self.tensors[f"{p}.ffn_down.weight"].t())

        probs = torch.softmax(torch.matmul(h2, self.tensors[f"{p}.ffn_gate_inp.weight"].t()), dim=-1)
        topk_w, topk_idx = torch.topk(probs, k=self.cfg.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)

        gate_exps = self.tensors[f"{p}.ffn_gate_exps.weight"]
        up_exps = self.tensors[f"{p}.ffn_up_exps.weight"]
        down_exps = self.tensors[f"{p}.ffn_down_exps.weight"]

        moe_out = torch.zeros_like(h2)
        for t in range(h2.shape[0]):
            ht = h2[t]
            acc = torch.zeros_like(ht)
            for k_i in range(self.cfg.top_k):
                eid = int(topk_idx[t, k_i].item())
                g = F.silu(torch.matmul(gate_exps[eid], ht))
                u = torch.matmul(up_exps[eid], ht)
                acc = acc + topk_w[t, k_i] * torch.matmul(down_exps[eid], g * u)
            moe_out[t] = acc
        return x + moe_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.cfg.n_layers):
            x = self.forward_layer(i, x)
        return x
