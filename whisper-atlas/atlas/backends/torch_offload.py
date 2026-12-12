"""ATLAS-132: dual-RTX-3050 layer-split & partial CPU/GPU offloading.

Places transformer layers across devices per an explicit plan — layers
``0..k`` on ``cuda:0``, ``k..m`` on ``cuda:1``, overflow layers on ``cpu`` —
or greedily by per-device memory budget, then executes the reference model
forward moving activations across device boundaries at each layer change.

The executor wraps a loaded ``TorchCudaModel`` (ATLAS-130): its weights are
re-homed per plan (embeddings, layer blocks, final norm/head each moved to
their assigned device), and the forward pass mirrors the golden reference
math exactly, transferring the residual stream whenever consecutive layers
live on different devices. Mixed ``cuda:0 + cuda:1`` and ``cuda:0 + cpu``
runs therefore match ``expected_logits_f32.npy`` within atol=1e-4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.backends.torch_cuda_model import TorchCudaModel


@dataclass
class OffloadPlan:
    """Device assignment for embed, each layer, and the lm_head."""

    layer_devices: list[str]
    embed_device: str = "cuda:0"
    head_device: str | None = None  # defaults to last layer's device
    norm_device: str | None = None

    def __post_init__(self):
        if self.head_device is None:
            self.head_device = self.layer_devices[-1] if self.layer_devices else self.embed_device
        if self.norm_device is None:
            self.norm_device = self.head_device


def layer_split_plan(n_layers: int, k: int, m: int,
                     first: str = "cuda:0", second: str = "cuda:1",
                     overflow: str = "cpu") -> OffloadPlan:
    """Layers ``0..k`` -> first, ``k..m`` -> second, ``m..`` -> overflow."""
    if not (0 <= k <= m <= n_layers):
        raise ValueError(f"require 0<=k<=m<=n_layers, got k={k} m={m} n={n_layers}")
    devices = []
    for i in range(n_layers):
        if i < k:
            devices.append(first)
        elif i < m:
            devices.append(second)
        else:
            devices.append(overflow)
    return OffloadPlan(layer_devices=devices,
                       embed_device=devices[0] if devices else first)


def budget_plan(layer_bytes: list[int], budgets: dict[str, int],
                embed_bytes: int = 0, head_bytes: int = 0) -> OffloadPlan:
    """Greedy placement: each component goes to the first device (in budget
    dict order) whose remaining budget fits it; ``cpu`` must be present as the
    final fallback and is treated as unbounded."""
    order = list(budgets.keys())
    if "cpu" not in budgets:
        raise ValueError("budgets must include a 'cpu' fallback device")
    remaining = dict(budgets)
    remaining["cpu"] = math.inf

    def place(nbytes: int, what: str) -> str:
        for dev in order:
            if remaining[dev] >= nbytes:
                remaining[dev] -= nbytes
                return dev
        raise RuntimeError(f"no device fits {what} ({nbytes} bytes)")

    embed_dev = place(embed_bytes, "embeddings")
    layer_devices = [place(b, f"layer {i}") for i, b in enumerate(layer_bytes)]
    head_dev = place(head_bytes, "lm_head")
    return OffloadPlan(layer_devices=layer_devices, embed_device=embed_dev,
                       head_device=head_dev)


def layer_byte_sizes(model: TorchCudaModel) -> tuple[int, list[int], int]:
    """(embed, per-layer, head+norm) parameter bytes of a loaded model."""
    m = model.module
    def nbytes(mod) -> int:
        return sum(p.numel() * p.element_size() for p in mod.parameters())
    per_layer = [nbytes(layer) for layer in m.layers]
    head = nbytes(m.lm_head) + m.norm.numel() * m.norm.element_size()
    return nbytes(m.embed_tokens), per_layer, head


class SplitExecutor:
    """Executes a TorchCudaModel with layers spread across devices per plan."""

    def __init__(self, model: TorchCudaModel, plan: OffloadPlan):
        self.model = model
        self.module = model.module
        self.plan = plan
        if len(plan.layer_devices) != len(self.module.layers):
            raise ValueError(f"plan has {len(plan.layer_devices)} layers, "
                             f"model has {len(self.module.layers)}")
        self._apply_plan(plan)

    def _apply_plan(self, plan: OffloadPlan) -> None:
        m = self.module
        m.embed_tokens.to(plan.embed_device)
        for layer, dev in zip(m.layers, plan.layer_devices):
            layer.to(dev)
        m.norm = nn.Parameter(m.norm.detach().to(plan.norm_device))
        m.lm_head.to(plan.head_device)

    def placements(self) -> dict[str, str]:
        out = {"embed": str(self.module.embed_tokens.weight.device)}
        for i, layer in enumerate(self.module.layers):
            out[f"layer{i}"] = str(next(layer.parameters()).device)
        out["lm_head"] = str(self.module.lm_head.weight.device)
        out["norm"] = str(self.module.norm.device)
        return out

    @torch.no_grad()
    def forward(self, token_ids: list[int]) -> torch.Tensor:
        """Logits (seq, vocab) on the lm_head device, mirroring the reference math."""
        m = self.module
        device = m.embed_tokens.weight.device
        idx = torch.tensor([list(token_ids)], dtype=torch.long, device=device)
        x = m.embed_tokens(idx)
        n_rep = m.n_heads // m.n_kv_heads
        for layer in m.layers:
            layer_dev = next(layer.parameters()).device
            if x.device != layer_dev:
                x = x.to(layer_dev)
            b, t = x.shape[0], x.shape[1]
            h = m._rms(x, layer["input_layernorm"][0])
            q = m._rope(layer["q_proj"](h).view(b, t, m.n_heads, m.head_dim).transpose(1, 2))
            k = m._rope(layer["k_proj"](h).view(b, t, m.n_kv_heads, m.head_dim).transpose(1, 2))
            v = layer["v_proj"](h).view(b, t, m.n_kv_heads, m.head_dim).transpose(1, 2)
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + layer["o_proj"](attn.transpose(1, 2).contiguous().view(b, t, m.d_model))
            h2 = m._rms(x, layer["post_attention_layernorm"][0])
            x = x + layer["down_proj"](F.silu(layer["gate_proj"](h2)) * layer["up_proj"](h2))
        x = x.to(m.norm.device)
        x = m._rms(x, m.norm).to(m.lm_head.weight.device)
        return m.lm_head(x)[0]

    def generate_greedy(self, prompt: list[int], n: int) -> list[int]:
        ids = list(prompt)
        out = []
        for _ in range(n):
            nxt = int(torch.argmax(self.forward(ids)[-1]).item())
            out.append(nxt)
            ids.append(nxt)
        return out


def split_model(model: TorchCudaModel, plan: OffloadPlan) -> SplitExecutor:
    return SplitExecutor(model, plan)
