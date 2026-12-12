"""Gemma-4 sparse MoE feed-forward block adapter (ATLAS-373).

Structure follows the tensor inventory of the real ``gemma-4-26B-A4B`` GGUF (128 experts, top-8) - per layer:

    ffn_norm              pre-norm of the DENSE branch          ffn_gate/up/down   dense GeGLU MLP (ff 2112)
    post_ffw_norm_1       post-norm of the dense branch
    ffn_gate_inp.weight   router projection (E x H)             ffn_gate_inp.scale router input scale (H)
    pre_ffw_norm_2        pre-norm of the EXPERT branch         ffn_gate_up_exps   fused gate|up per expert (E x 2I x H)
    ffn_down_exps.weight  per-expert down (E x H x I)           ffn_down_exps.scale per-expert output scale (E)
    post_ffw_norm_2       post-norm of the expert branch        post_ffw_norm      final post-norm of (dense + experts)
    layer_output_scale    scalar applied to the layer output

Forward (``h`` = residual stream entering the feed-forward half of the layer):

    dense   = post_ffw_norm_1( mlp( ffn_norm(h) ) )
    router  : r = rms(h) * scale * H**-0.5 ; probs = softmax(r @ W_router.T) ; top-k, renormalised to sum 1
    experts : sum_i w_i * s_i * down_i( gelu_tanh(gate_i(x)) * up_i(x) ),  x = pre_ffw_norm_2(h)
    out     = ( h + post_ffw_norm( dense + post_ffw_norm_2(experts) ) ) * layer_output_scale

Norm weights are the GGUF values used as-is (``x * rsqrt(mean(x^2)+eps) * w``; the converter already folded Gemma's
``1 + w``).  Routing and sparse execution reuse ``atlas.moe.router.route_experts`` and ``atlas.moe.dispatch``: only
experts that were selected run, each exactly once on its gathered token batch.  Experts may be materialized lazily
(``LazyExperts``) so a 26B model never needs all 128 expert matrices decoded at once.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.config import MoEConfig, MoEConfigError
from atlas.moe.dispatch import dispatch_tokens
from atlas.moe.router import route_experts


@dataclass(frozen=True)
class Gemma4MoEDims:
    hidden: int
    expert_ff: int
    dense_ff: int
    eps: float


def gemma4_moe_config(meta: Mapping[str, Any]) -> Tuple[MoEConfig, Gemma4MoEDims]:
    """Parse ``gemma4.*`` GGUF metadata. Missing/contradictory values raise ``MoEConfigError`` (nothing guessed)."""
    if str(meta.get("general.architecture", "")).lower() != "gemma4":
        raise MoEConfigError("general.architecture", meta.get("general.architecture"), "not a gemma4 model")
    need = {"experts": "gemma4.expert_count", "top_k": "gemma4.expert_used_count",
            "expert_ff": "gemma4.expert_feed_forward_length", "dense_ff": "gemma4.feed_forward_length",
            "hidden": "gemma4.embedding_length", "eps": "gemma4.attention.layer_norm_rms_epsilon"}
    for key in need.values():
        if key not in meta:
            raise MoEConfigError(key, None, "missing from GGUF metadata")
    cfg = MoEConfig(num_experts=meta[need["experts"]], top_k=meta[need["top_k"]], norm_topk_prob=True,
                    routing_func="softmax", expert_ffn_dim=meta[need["expert_ff"]], arch=None)
    return cfg, Gemma4MoEDims(int(meta[need["hidden"]]), int(meta[need["expert_ff"]]), int(meta[need["dense_ff"]]),
                              float(meta[need["eps"]]))


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) [* weight]`` computed in float32, returned in x.dtype."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


class Gemma4Router(nn.Module):
    """RMS (no weight) -> * scale * H**-0.5 -> linear -> (indices, renormalised top-k probabilities)."""

    def __init__(self, config: MoEConfig, proj: torch.Tensor, scale: torch.Tensor, eps: float) -> None:
        super().__init__()
        if proj.ndim != 2 or proj.shape[0] != config.num_experts:
            raise ValueError(f"router proj must be (num_experts={config.num_experts}, hidden), got {tuple(proj.shape)}")
        if scale.shape != (proj.shape[1],):
            raise ValueError(f"router scale must be ({proj.shape[1]},), got {tuple(scale.shape)}")
        self.config, self.eps = config, float(eps)
        self.register_buffer("proj", proj.float())
        self.register_buffer("scale", scale.float())

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        x = rms_norm(h.float(), None, self.eps) * self.scale * (self.proj.shape[1] ** -0.5)
        return x @ self.proj.T

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return route_experts(self.logits(h), self.config)


class Gemma4Expert:
    """One expert as a callable: ``s * down(gelu_tanh(gate(x)) * up(x))`` on a gathered ``(n, H)`` token batch."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, scale: float | torch.Tensor) -> None:
        two_i, h = gate_up.shape
        if two_i % 2 or down.shape != (h, two_i // 2):
            raise ValueError(f"expert shapes inconsistent: gate_up {tuple(gate_up.shape)}, down {tuple(down.shape)}")
        self.i = two_i // 2
        self.gate_up, self.down, self.scale = gate_up, down, float(scale)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        gate, up = (xf @ self.gate_up.float().T).split(self.i, dim=-1)
        return ((F.gelu(gate, approximate="tanh") * up) @ self.down.float().T * self.scale).to(x.dtype)


class FusedExperts(Sequence):
    """Experts viewing fused ``(E, 2I, H)`` / ``(E, H, I)`` tensors - views only, no weight copies."""

    def __init__(self, gate_up: torch.Tensor, down: torch.Tensor, scales: torch.Tensor) -> None:
        if gate_up.ndim != 3 or down.ndim != 3 or gate_up.shape[0] != down.shape[0] or scales.shape != (gate_up.shape[0],):
            raise ValueError("fused expert tensors must be (E,2I,H), (E,H,I) and scales (E,)")
        self.gate_up, self.down, self.scales = gate_up, down, scales
        self.calls = [0] * gate_up.shape[0]

    def __len__(self) -> int:
        return self.gate_up.shape[0]

    def __getitem__(self, i: int) -> Callable[[torch.Tensor], torch.Tensor]:
        expert = Gemma4Expert(self.gate_up[i], self.down[i], self.scales[i])

        def run(x: torch.Tensor) -> torch.Tensor:
            self.calls[i] += 1
            return expert(x)
        return run


class LazyExperts(Sequence):
    """Experts decoded on first use by ``loader(i) -> (gate_up, down, scale)``; unselected experts are never loaded."""

    def __init__(self, num_experts: int, loader: Callable[[int], Tuple[torch.Tensor, torch.Tensor, float]]) -> None:
        self._n, self._loader = num_experts, loader
        self.loaded: dict[int, Gemma4Expert] = {}

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> Callable[[torch.Tensor], torch.Tensor]:
        if not 0 <= i < self._n:
            raise IndexError(i)

        def run(x: torch.Tensor) -> torch.Tensor:
            if i not in self.loaded:
                self.loaded[i] = Gemma4Expert(*self._loader(i))
            return self.loaded[i](x)
        return run


class Gemma4MoEBlock(nn.Module):
    def __init__(self, config: MoEConfig, dims: Gemma4MoEDims, router: Gemma4Router, experts: Sequence,
                 dense_gate: torch.Tensor, dense_up: torch.Tensor, dense_down: torch.Tensor,
                 norms: Mapping[str, torch.Tensor], layer_scale: float | torch.Tensor = 1.0) -> None:
        super().__init__()
        required = ("ffn_norm", "post_ffw_norm_1", "pre_ffw_norm_2", "post_ffw_norm_2", "post_ffw_norm")
        missing = [n for n in required if n not in norms]
        if missing:
            raise ValueError(f"missing norm weights: {missing}")
        if len(experts) != config.num_experts:
            raise ValueError(f"expected {config.num_experts} experts, got {len(experts)}")
        h = dims.hidden
        for n in required:
            if norms[n].shape != (h,):
                raise ValueError(f"{n} must have shape ({h},), got {tuple(norms[n].shape)}")
        if dense_gate.shape != (dims.dense_ff, h) or dense_up.shape != (dims.dense_ff, h) or dense_down.shape != (h, dims.dense_ff):
            raise ValueError("dense MLP tensors must be gate/up (ff, H) and down (H, ff)")
        self.config, self.dims, self.router, self.experts = config, dims, router, experts
        for name, t in (("dense_gate", dense_gate), ("dense_up", dense_up), ("dense_down", dense_down)):
            self.register_buffer(name, t.float())
        for n in required:
            self.register_buffer(n, norms[n].float())
        self.register_buffer("layer_scale", torch.as_tensor(float(layer_scale)))

    def dense_branch(self, h: torch.Tensor) -> torch.Tensor:
        x = rms_norm(h, self.ffn_norm, self.dims.eps).float()
        y = (F.gelu(x @ self.dense_gate.T, approximate="tanh") * (x @ self.dense_up.T)) @ self.dense_down.T
        return rms_norm(y, self.post_ffw_norm_1, self.dims.eps)

    def expert_branch(self, h: torch.Tensor) -> torch.Tensor:
        indices, weights = self.router(h)
        x = rms_norm(h, self.pre_ffw_norm_2, self.dims.eps)
        y = dispatch_tokens(x.float(), indices, weights.float(), self.experts)
        return rms_norm(y, self.post_ffw_norm_2, self.dims.eps)

    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if h.shape[-1] != self.dims.hidden or h.ndim < 2:
            raise ValueError(f"hidden must be (..., tokens, {self.dims.hidden}), got {tuple(h.shape)}")
        if not h.is_floating_point() or not torch.isfinite(h).all():
            raise ValueError("hidden must be finite floating point")
        ff = rms_norm(self.dense_branch(h).float() + self.expert_branch(h).float(), self.post_ffw_norm, self.dims.eps)
        return ((h.float() + ff) * self.layer_scale).to(h.dtype)


def block_from_tensors(config: MoEConfig, dims: Gemma4MoEDims, t: Mapping[str, torch.Tensor]) -> Gemma4MoEBlock:
    """Build a block from float tensors named like the GGUF layer tensors (without the ``blk.N.`` prefix).

    ``ffn_gate_up_exps`` (E, 2I, H), ``ffn_down_exps`` (E, H, I), ``ffn_down_exps.scale`` (E,), ``ffn_gate_inp``
    (E, H), ``ffn_gate_inp.scale`` (H,), ``ffn_gate``/``ffn_up`` (ff, H), ``ffn_down`` (H, ff), the five norms and
    ``layer_output_scale``.
    """
    router = Gemma4Router(config, t["ffn_gate_inp"], t["ffn_gate_inp.scale"], dims.eps)
    experts = FusedExperts(t["ffn_gate_up_exps"], t["ffn_down_exps"], t["ffn_down_exps.scale"])
    norms = {n: t[n] for n in ("ffn_norm", "post_ffw_norm_1", "pre_ffw_norm_2", "post_ffw_norm_2", "post_ffw_norm")}
    return Gemma4MoEBlock(config, dims, router, experts, t["ffn_gate"], t["ffn_up"], t["ffn_down"], norms,
                          t.get("layer_output_scale", 1.0))
