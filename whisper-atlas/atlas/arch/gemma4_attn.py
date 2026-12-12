"""Configurable alternating local/global GQA, QK RMSNorm and Gemma soft-caps.

Layer schedules and numerical constants are model configuration, not guessed
from an architecture name. The default schedule alternates local then global.
Learned RMSNorm weights are zero-centered (1 + weight), as in Gemma.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch


def softcap_logits(logits: torch.Tensor, cap: float | None) -> torch.Tensor:
    if cap is None:
        return logits
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError("soft-cap must be positive and finite")
    return (cap * torch.tanh(logits.float() / cap)).to(logits.dtype)


def qk_rms_norm(tensor: torch.Tensor, weight: torch.Tensor | None = None,
                *, eps: float = 1e-6) -> torch.Tensor:
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("RMSNorm epsilon must be positive and finite")
    normalized = tensor.float() * torch.rsqrt(
        tensor.float().square().mean(dim=-1, keepdim=True) + eps
    )
    if weight is not None:
        if weight.device != tensor.device or weight.shape not in (
            (tensor.shape[-1],), (tensor.shape[1], tensor.shape[-1])
        ):
            raise ValueError("QK norm weight must match head dimension, heads and device")
        gamma = weight.float()
        if gamma.ndim == 2:
            gamma = gamma[None, :, None, :]
        normalized = normalized * (1 + gamma)
    return normalized.to(tensor.dtype)


class GemmaAttention:
    def __init__(self, sliding_window: int, *, layer_types: Sequence[str] | None = None,
                 qk_norm_eps: float = 1e-6, attention_softcap: float | None = None,
                 final_softcap: float | None = None,
                 query_pre_attn_scalar: float | None = None):
        if (isinstance(sliding_window, bool) or not isinstance(sliding_window, int)
                or sliding_window < 1):
            raise ValueError("sliding_window must be a positive integer")
        for name, value in (("qk_norm_eps", qk_norm_eps),
                            ("attention_softcap", attention_softcap),
                            ("final_softcap", final_softcap),
                            ("query_pre_attn_scalar", query_pre_attn_scalar)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite")
        if qk_norm_eps is None:
            raise ValueError("qk_norm_eps is required")
        if layer_types is not None and (
            not layer_types or any(kind not in ("sliding", "global") for kind in layer_types)
        ):
            raise ValueError("layer_types must contain sliding/global entries")
        self.sliding_window = sliding_window
        self.layer_types = tuple(layer_types) if layer_types is not None else None
        self.qk_norm_eps = qk_norm_eps
        self.attention_softcap = attention_softcap
        self.final_softcap = final_softcap
        self.query_pre_attn_scalar = query_pre_attn_scalar

    def layer_type(self, layer_index: int) -> str:
        if isinstance(layer_index, bool) or not isinstance(layer_index, int) or layer_index < 0:
            raise ValueError("layer_index must be a nonnegative integer")
        if self.layer_types is None:
            return "sliding" if layer_index % 2 == 0 else "global"
        if layer_index >= len(self.layer_types):
            raise ValueError("layer_index is outside configured layer schedule")
        return self.layer_types[layer_index]

    def cap_output_logits(self, logits: torch.Tensor) -> torch.Tensor:
        return softcap_logits(logits, self.final_softcap)

    @staticmethod
    def _positions(positions: torch.Tensor | None, length: int,
                   start: int, device: torch.device) -> torch.Tensor:
        if positions is None:
            return torch.arange(start, start + length, device=device)
        if (positions.shape != (length,) or positions.device != device or
                positions.dtype not in (torch.int32, torch.int64)):
            raise ValueError("positions must be a device-local integer vector of sequence length")
        if (positions < 0).any() or (positions[1:] <= positions[:-1]).any():
            raise ValueError("positions must be nonnegative and strictly increasing")
        return positions

    def __call__(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
        *, layer_index: int,
        query_positions: torch.Tensor | None = None,
        key_positions: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        query_norm_weight: torch.Tensor | None = None,
        key_norm_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kind = self.layer_type(layer_index)
        for tensor in (query, key, value):
            if (not isinstance(tensor, torch.Tensor) or tensor.ndim != 4 or
                    not tensor.is_floating_point() or min(tensor.shape) < 1):
                raise ValueError("Q/K/V must be nonempty floating [batch, heads, tokens, dim] tensors")
        if (query.device != key.device or query.device != value.device or
                query.dtype != key.dtype or query.dtype != value.dtype):
            raise ValueError("Q/K/V must have the same device and dtype")
        if (key.shape != value.shape or query.shape[0] != key.shape[0] or
                query.shape[-1] != key.shape[-1] or query.shape[1] % key.shape[1]):
            raise ValueError("incompatible Q/K/V geometry or GQA head ratio")
        q_len, k_len = query.shape[2], key.shape[2]
        if query_positions is None and q_len > k_len:
            raise ValueError("query length cannot exceed key length without explicit positions")
        if (query_positions is None) != (key_positions is None):
            raise ValueError("provide both query_positions and key_positions")
        q_pos = self._positions(query_positions, q_len, k_len - q_len, query.device)
        k_pos = self._positions(key_positions, k_len, 0, key.device)
        allowed = k_pos[None, :] <= q_pos[:, None]
        if kind == "sliding":
            allowed &= k_pos[None, :] > q_pos[:, None] - self.sliding_window
        q = qk_rms_norm(query, query_norm_weight, eps=self.qk_norm_eps)
        k = qk_rms_norm(key, key_norm_weight, eps=self.qk_norm_eps)
        ratio = query.shape[1] // key.shape[1]
        if ratio != 1:
            k = k.repeat_interleave(ratio, dim=1)
            value = value.repeat_interleave(ratio, dim=1)
        scalar = self.query_pre_attn_scalar or query.shape[-1]
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(scalar)
        scores = softcap_logits(scores, self.attention_softcap)
        if attention_mask is not None:
            if attention_mask.dtype != torch.bool or attention_mask.device != query.device:
                raise ValueError("attention_mask must be a device-local bool tensor")
            if attention_mask.ndim not in (2, 4):
                raise ValueError("attention_mask must be [queries, keys] or [batch, heads, queries, keys]")
            if torch.broadcast_shapes(attention_mask.shape, scores.shape) != scores.shape:
                raise ValueError("attention_mask cannot expand attention score shape")
            allowed = allowed & attention_mask
        scores = scores.masked_fill(~allowed, -torch.inf)
        # Fully padded query rows have zero output, not NaN softmax.
        scores = torch.where(allowed.any(dim=-1, keepdim=True), scores, torch.zeros_like(scores))
        probabilities = torch.softmax(scores, dim=-1) * allowed
        return torch.matmul(probabilities, value.float()).to(query.dtype)


def main() -> int:
    from torch.nn import functional as F

    generator = torch.Generator().manual_seed(390)
    q = torch.randn(1, 4, 8, 16, generator=generator)
    k = torch.randn(1, 2, 8, 16, generator=generator)
    v = torch.randn(1, 2, 8, 16, generator=generator)
    attention = GemmaAttention(4)
    normalized_q = qk_rms_norm(q)
    normalized_k = qk_rms_norm(k).repeat_interleave(2, 1)
    for layer in (0, 1):
        position = torch.arange(8)
        mask = position[None, :] <= position[:, None]
        if layer == 0:
            mask &= position[None, :] > position[:, None] - 4
        expected = F.scaled_dot_product_attention(
            normalized_q, normalized_k, v.repeat_interleave(2, 1),
            attn_mask=mask, dropout_p=0,
        )
        actual = attention(q, k, v, layer_index=layer)
        if not torch.allclose(actual, expected, atol=1e-5, rtol=1e-5):
            raise AssertionError("Gemma QK-normalized attention differs from SDPA")
    capped = softcap_logits(torch.tensor([-1000.0, 0, 1000.0]), 30)
    if capped.tolist() != [-30.0, 0.0, 30.0]:
        raise AssertionError("final tanh soft-cap failed")
    print("alternating local/global GQA and QKNorm match SDPA; final logits capped at 30")
    print("ATLAS_390_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
