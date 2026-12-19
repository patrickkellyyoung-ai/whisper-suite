"""WHISP-SILICON-077: Unified Transformer Layer Block (Dense + MoE + Hybrid Attention).

One block implementation covering the pure-silicon transformer stack:

* Pre-norm RMSNorm (with residual), RoPE attention with GQA
  (``attn_kind="gqa"``) and causal masking, sliding-window support.
* Gated linear attention (``attn_kind="linear"``): elu+1 feature map,
  decay-gated recurrent state - the DeltaNet-family path used by
  Qwen3.5-style hybrid stacks.
* FFN dispatch: dense SwiGLU, or MoE with top-k softmax routing over
  RAM/GPU expert banks (same routing semantics as
  ``atlas_core::moe::dispatcher``).
* KV-cache decode: pass a :class:`BlockKVCache` to run single-token
  steps that reproduce full-prefill outputs row-for-row.

Math runs through torch on CPU or CUDA; the NVRTC bridge is verified
live by the acceptance suite.  Zero llama.cpp dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

__all__ = [
    "BlockConfig", "DenseWeights", "MoEWeights", "BlockKVCache",
    "LinearAttnState", "transformer_block_forward", "rms_norm",
    "apply_rope", "silu", "swiglu_ffn",
]


@dataclass
class BlockConfig:
    hidden: int
    n_heads: int
    n_kv_heads: int
    intermediate: int
    n_experts: int = 0                 # 0 => dense FFN
    top_k: int = 2
    rope_theta: float = 10000.0
    eps: float = 1e-6
    attn_kind: str = "gqa"             # "gqa" | "linear"
    sliding_window: Optional[int] = None
    linear_decay: float = 0.9

    def validate(self):
        if self.hidden < 1 or self.n_heads < 1 or self.n_kv_heads < 1:
            raise ValueError("hidden/n_heads/n_kv_heads must be >= 1")
        if self.hidden % self.n_heads:
            raise ValueError("hidden must divide evenly by n_heads")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be a multiple of n_kv_heads")
        if self.intermediate < 1:
            raise ValueError("intermediate must be >= 1")
        if self.attn_kind not in ("gqa", "linear"):
            raise ValueError(f"attn_kind must be gqa|linear, got {self.attn_kind!r}")
        if self.n_experts == 1:
            raise ValueError("n_experts=1 is degenerate; use 0 (dense) or >=2")
        if self.n_experts and not 1 <= self.top_k <= self.n_experts:
            raise ValueError("top_k must be in [1, n_experts] for MoE")


@dataclass
class ExpertWeights:
    gate: torch.Tensor    # [intermediate, hidden]
    up: torch.Tensor      # [intermediate, hidden]
    down: torch.Tensor    # [hidden, intermediate]


@dataclass
class DenseWeights:
    attn_norm: torch.Tensor
    wq: torch.Tensor      # [n_heads*head_dim, hidden]
    wk: torch.Tensor      # [n_kv*head_dim, hidden]
    wv: torch.Tensor      # [n_kv*head_dim, hidden]
    wo: torch.Tensor      # [hidden, n_heads*head_dim]
    ffn_norm: torch.Tensor
    gate: torch.Tensor    # [intermediate, hidden]
    up: torch.Tensor      # [intermediate, hidden]
    down: torch.Tensor    # [hidden, intermediate]
    q_bias: Optional[torch.Tensor] = None   # Qwen-style projection biases
    k_bias: Optional[torch.Tensor] = None
    v_bias: Optional[torch.Tensor] = None


@dataclass
class MoEWeights:
    attn_norm: torch.Tensor
    wq: torch.Tensor
    wk: torch.Tensor
    wv: torch.Tensor
    wo: torch.Tensor
    ffn_norm: torch.Tensor
    router: torch.Tensor          # [n_experts, hidden]
    experts: list                 # list[ExpertWeights]


@dataclass
class BlockKVCache:
    """Per-layer KV cache for GQA decode steps."""
    k: Optional[torch.Tensor] = None   # [n_kv_heads, seq, head_dim]
    v: Optional[torch.Tensor] = None
    offset: int = 0                    # absolute position of the next token

    def append(self, k_new, v_new):
        if self.k is None:
            self.k, self.v = k_new, v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=1)
            self.v = torch.cat([self.v, v_new], dim=1)
        self.offset += k_new.shape[1]


@dataclass
class LinearAttnState:
    s: Optional[torch.Tensor] = None   # [n_heads, head_dim_k, head_dim_v]
    offset: int = 0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


def _rope_tables(positions: torch.Tensor, head_dim: int, theta: float,
                 device, dtype) -> tuple:
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    angles = positions.float().unsqueeze(-1) * freqs  # [seq, half]
    cos = angles.cos().to(dtype)
    sin = angles.sin().to(dtype)
    return cos, sin


def apply_rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """x: [heads, seq, head_dim]; rotate-half RoPE at absolute positions."""
    head_dim = x.shape[-1]
    if head_dim % 2:
        raise ValueError("RoPE requires an even head_dim")
    cos, sin = _rope_tables(positions, head_dim, theta, x.device, x.dtype)
    cos = cos.unsqueeze(0)  # [1, seq, half]
    sin = sin.unsqueeze(0)
    x1 = x[..., :head_dim // 2]
    x2 = x[..., head_dim // 2:]
    rotated = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return rotated.to(x.dtype)


def swiglu_ffn(x: torch.Tensor, gate_w, up_w, down_w) -> torch.Tensor:
    return F.linear(silu(F.linear(x, gate_w)) * F.linear(x, up_w), down_w)


def _gqa_attention(q, k_all, v_all, cfg: BlockConfig, start_pos: int):
    """Causal GQA attention. q:[H,S,D] k_all/v_all:[kvH,S_total,D]."""
    heads, seq, _ = q.shape
    kv_heads = k_all.shape[0]
    group = heads // kv_heads
    k_rep = k_all.repeat_interleave(group, dim=0)
    v_rep = v_all.repeat_interleave(group, dim=0)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = torch.matmul(q, k_rep.transpose(-1, -2)) * scale  # [H,S,S_total]
    total = k_all.shape[1]
    q_pos = torch.arange(start_pos, start_pos + seq, device=q.device).unsqueeze(1)
    k_pos = torch.arange(total, device=q.device).unsqueeze(0)
    mask = k_pos > q_pos
    if cfg.sliding_window is not None:
        mask = mask | ((q_pos - k_pos) >= cfg.sliding_window)
    scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
    attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(attn, v_rep)


def _linear_attention(q, k, v, cfg: BlockConfig, state: Optional[LinearAttnState],
                      start_pos: int):
    """Gated linear attention (elu+1 feature map, decayed recurrent state)."""
    heads, seq, d = q.shape
    phi = lambda t: F.elu(t) + 1.0  # feature map
    qf, kf = phi(q.float()), phi(k.float())
    if state is not None and state.s is not None:
        s = state.s.to(q.device, q.dtype)
    else:
        s = torch.zeros(heads, d, v.shape[-1], device=q.device, dtype=q.dtype)
    outs = []
    decay = cfg.linear_decay
    for t in range(seq):
        s = s * decay + kf[:, t].unsqueeze(-1) * v[:, t].unsqueeze(1)
        outs.append(torch.einsum("hd,hde->he", qf[:, t], s))
    out = torch.stack(outs, dim=1)
    if state is not None:
        state.s = s
        state.offset = start_pos + seq
    return out


def transformer_block_forward(
    x: torch.Tensor,
    weights,
    cfg: BlockConfig,
    kv_cache: Optional[BlockKVCache] = None,
    linear_state: Optional[LinearAttnState] = None,
) -> torch.Tensor:
    """One pre-norm transformer block: RMSNorm -> Attention -> residual
    -> RMSNorm -> FFN (dense SwiGLU or top-k MoE) -> residual.

    x: [seq, hidden].  With a kv_cache and seq==1 this is a decode
    step continuing from absolute position kv_cache.offset.
    """
    cfg.validate()
    if x.ndim != 2 or x.shape[1] != cfg.hidden:
        raise ValueError(f"expected input [seq, {cfg.hidden}], got {tuple(x.shape)}")
    seq = x.shape[0]
    head_dim = cfg.hidden // cfg.n_heads
    if kv_cache is not None:
        start_pos = kv_cache.offset
    elif linear_state is not None:
        start_pos = linear_state.offset
    else:
        start_pos = 0

    h = rms_norm(x, weights.attn_norm, cfg.eps)
    q = F.linear(h, weights.wq, getattr(weights, "q_bias", None)).view(seq, cfg.n_heads, head_dim).transpose(0, 1)
    k = F.linear(h, weights.wk, getattr(weights, "k_bias", None)).view(seq, cfg.n_kv_heads, head_dim).transpose(0, 1)
    v = F.linear(h, weights.wv, getattr(weights, "v_bias", None)).view(seq, cfg.n_kv_heads, head_dim).transpose(0, 1)
    positions = torch.arange(start_pos, start_pos + seq, device=x.device)
    q = apply_rope(q, positions, cfg.rope_theta)
    if cfg.attn_kind == "gqa":
        k = apply_rope(k, positions, cfg.rope_theta)
        if kv_cache is not None:
            kv_cache.append(k, v)
            attn_out = _gqa_attention(q, kv_cache.k, kv_cache.v, cfg, start_pos)
        else:
            attn_out = _gqa_attention(q, k, v, cfg, start_pos)
    else:  # linear
        if kv_cache is not None:
            # linear attention keeps state in `linear_state`, not KV blocks
            raise ValueError("linear attention does not use BlockKVCache; pass linear_state")
        # expand kv heads to full heads for the recurrent path
        group = cfg.n_heads // cfg.n_kv_heads
        k_full = k.repeat_interleave(group, dim=0)
        v_full = v.repeat_interleave(group, dim=0)
        attn_out = _linear_attention(q, k_full, v_full, cfg, linear_state, start_pos)
    attn_merged = attn_out.transpose(0, 1).reshape(seq, cfg.n_heads * head_dim)
    x = x + F.linear(attn_merged, weights.wo)

    h2 = rms_norm(x, weights.ffn_norm, cfg.eps)
    if cfg.n_experts == 0:
        ffn_out = swiglu_ffn(h2, weights.gate, weights.up, weights.down)
    else:
        if not isinstance(weights, MoEWeights):
            raise ValueError("MoE config requires MoEWeights")
        logits = F.linear(h2, weights.router)                     # [seq, E]
        topv, topi = torch.topk(logits, cfg.top_k, dim=-1)
        gates = torch.softmax(topv.float(), dim=-1).to(h2.dtype)
        ffn_out = torch.zeros_like(h2)
        for slot in range(cfg.top_k):
            idx = topi[:, slot]
            w = gates[:, slot].unsqueeze(-1)
            for e in idx.unique().tolist():
                mask = idx == e
                ew = weights.experts[e]
                ffn_out[mask] = ffn_out[mask] + w[mask] * swiglu_ffn(
                    h2[mask], ew.gate, ew.up, ew.down)
    return x + ffn_out
