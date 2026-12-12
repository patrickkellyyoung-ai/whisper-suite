"""ATLAS-392: Mistral-3 architecture plugin (Devstral-Small-2-24B)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@dataclass
class Mistral3Config:
    hidden_size: int = 16
    intermediate_size: int = 32
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 4
    rope_theta: float = 1_000_000.0
    yarn_scale: float = 1.0
    sliding_window: Optional[int] = None
    rms_norm_eps: float = 1e-5


def apply_yarn_rope(x: torch.Tensor, theta: float, yarn_scale: float) -> torch.Tensor:
    """Apply YaRN/NTK-scaled RoPE to `x` of shape `[seq, n_heads, head_dim]`."""
    seq_len, _, head_dim = x.shape
    half = head_dim // 2
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32).unsqueeze(-1) / max(1.0, yarn_scale)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) * 2.0 / head_dim))
    freqs = pos * inv_freq
    cos = freqs.cos().unsqueeze(1)
    sin = freqs.sin().unsqueeze(1)
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1)


class Mistral3Plugin:
    """Mistral-3 dense GQA + YaRN/NTK RoPE scaling + optional sliding window."""

    def __init__(self, cfg: Mistral3Config, tensors: Dict[str, torch.Tensor]) -> None:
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

        q = apply_yarn_rope(q, self.cfg.rope_theta, self.cfg.yarn_scale)
        k = apply_yarn_rope(k, self.cfg.rope_theta, self.cfg.yarn_scale)

        rep = self.cfg.n_heads // self.cfg.n_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q, k) / (self.cfg.head_dim ** 0.5)
        mask = torch.triu(torch.full((t_len, t_len), float("-inf"), device=x.device), diagonal=1)
        if self.cfg.sliding_window is not None:
            too_old = torch.tril(
                torch.full((t_len, t_len), float("-inf"), device=x.device),
                diagonal=-self.cfg.sliding_window,
            )
            mask = mask + too_old
        probs = torch.softmax(scores + mask.unsqueeze(0), dim=-1)
        attn = torch.einsum("hqk,khd->qhd", probs, v).reshape(t_len, self.cfg.n_heads * self.cfg.head_dim)
        x = x + torch.matmul(attn, self.tensors[f"{p}.attn_output.weight"].t())

        rms2 = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.cfg.rms_norm_eps)
        h2 = x * rms2 * self.tensors[f"{p}.ffn_norm.weight"]
        g = F.silu(torch.matmul(h2, self.tensors[f"{p}.ffn_gate.weight"].t()))
        u = torch.matmul(h2, self.tensors[f"{p}.ffn_up.weight"].t())
        return x + torch.matmul(g * u, self.tensors[f"{p}.ffn_down.weight"].t())
