"""ATLAS-395: Muse-Glimmer dense GQA transformer architecture plugin."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from atlas.arch.mistral3 import apply_yarn_rope


@dataclass
class MuseGlimmerConfig:
    hidden_size: int = 16
    intermediate_size: int = 32
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 4
    rope_theta: float = 500_000.0
    rms_norm_eps: float = 1e-5


class MuseGlimmerPlugin:
    """Muse-Glimmer dense GQA transformer architecture plugin."""

    def __init__(self, cfg: MuseGlimmerConfig, tensors: Dict[str, torch.Tensor]) -> None:
        self.cfg = cfg
        self.tensors = tensors

    def forward_block(self, layer_idx: int, x: torch.Tensor) -> torch.Tensor:
        p = f"blk.{layer_idx}"
        t_len, _ = x.shape
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h = x * rms * self.tensors[f"{p}.attn_norm.weight"]

        q = torch.matmul(h, self.tensors[f"{p}.attn_q.weight"].t()).view(t_len, self.cfg.n_heads, self.cfg.head_dim)
        k = torch.matmul(h, self.tensors[f"{p}.attn_k.weight"].t()).view(t_len, self.cfg.n_kv_heads, self.cfg.head_dim)
        v = torch.matmul(h, self.tensors[f"{p}.attn_v.weight"].t()).view(t_len, self.cfg.n_kv_heads, self.cfg.head_dim)

        q = apply_yarn_rope(q, self.cfg.rope_theta, 1.0)
        k = apply_yarn_rope(k, self.cfg.rope_theta, 1.0)

        rep = self.cfg.n_heads // self.cfg.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q, k) / (self.cfg.head_dim ** 0.5)
        mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=x.device), diagonal=1)
        probs = torch.softmax(scores + mask.unsqueeze(0), dim=-1)
        attn = torch.einsum("hqk,khd->qhd", probs, v).reshape(t_len, self.cfg.n_heads * self.cfg.head_dim)
        x = x + torch.matmul(attn, self.tensors[f"{p}.attn_output.weight"].t())

        rms2 = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h2 = x * rms2 * self.tensors[f"{p}.ffn_norm.weight"]
        g = F.silu(torch.matmul(h2, self.tensors[f"{p}.ffn_gate.weight"].t()))
        u = torch.matmul(h2, self.tensors[f"{p}.ffn_up.weight"].t())
        return x + torch.matmul(g * u, self.tensors[f"{p}.ffn_down.weight"].t())
