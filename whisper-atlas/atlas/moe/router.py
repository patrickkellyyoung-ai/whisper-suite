"""Exact sparse expert gating from logits, with selection-only correction bias.

Softmax scores cover every expert before top-k selection. Sigmoid correction
bias changes membership, never the returned mixture weights. Selected weights
can be renormalized and scaled according to the shared MoEConfig contract.
Ties select the lowest expert index deterministically on CPU and CUDA.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.config import MoEConfig


def route_experts(logits: torch.Tensor, config: MoEConfig,
                  bias: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(expert_indices, weights)`` shaped ``logits.shape[:-1] + (k,)``.

    DeepSeek group-limited selection uses each group's maximum score without
    correction bias, or the sum of its best two corrected scores with bias.
    The correction affects both group and expert membership, not weight values.
    FP16/BF16 gates compute in FP32; FP64 gates retain their precision.
    """
    if not isinstance(config, MoEConfig):
        raise TypeError("config must be a MoEConfig")
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("router logits must be a floating-point torch Tensor")
    if logits.ndim < 1 or logits.shape[-1] != config.num_experts:
        raise ValueError("last logits dimension must equal num_experts")
    if not torch.isfinite(logits).all():
        raise ValueError("router logits must be finite")
    dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    values = logits.to(dtype=dtype)
    log_scores = (F.log_softmax(values, dim=-1) if config.routing_func == "softmax"
                  else F.logsigmoid(values))
    scores = log_scores.exp()
    selection = log_scores
    if bias is not None:
        if not isinstance(bias, torch.Tensor) or not bias.is_floating_point():
            raise TypeError("correction bias must be a floating-point torch Tensor")
        if bias.shape != (config.num_experts,) or bias.device != logits.device:
            raise ValueError("correction bias must have shape (num_experts,) on the logits device")
        if not torch.isfinite(bias).all():
            raise ValueError("correction bias must be finite")
        selection = scores + bias.to(dtype=dtype)
        if not torch.isfinite(selection).all():
            raise ValueError("corrected selection scores overflowed")
    if config.is_grouped:
        groups = selection.reshape(*selection.shape[:-1],
                                   config.n_group, config.experts_per_group)
        if bias is None:
            group_scores = groups.amax(dim=-1)
        else:
            group_scores = groups.sort(dim=-1, descending=True).values[
                ..., :min(2, config.experts_per_group)].sum(dim=-1)
        group_ids = torch.argsort(group_scores, dim=-1, descending=True, stable=True)[
            ..., :config.topk_group]
        allowed_groups = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(
            -1, group_ids, True)
        allowed = allowed_groups.unsqueeze(-1).expand_as(groups).reshape_as(selection)
        selection = selection.masked_fill(~allowed, -torch.inf)
    indices = torch.argsort(selection, dim=-1, descending=True, stable=True)[..., :config.top_k]
    selected_logs = log_scores.gather(-1, indices)
    if config.norm_topk_prob:
        # Log-space normalization still works when all selected sigmoid scores
        # underflow, or a correction bias chooses tiny softmax probabilities.
        weights = F.softmax(selected_logs, dim=-1)
    else:
        weights = selected_logs.exp()
    weights = weights * config.routed_scale
    if not torch.isfinite(weights).all():
        raise ValueError("routed weights overflowed")
    return indices, weights


class MoERouter:
    def __init__(self, config: MoEConfig):
        if not isinstance(config, MoEConfig):
            raise TypeError("config must be a MoEConfig")
        self.config = config

    def __call__(self, logits: torch.Tensor, bias: torch.Tensor | None = None
                 ) -> tuple[torch.Tensor, torch.Tensor]:
        return route_experts(logits, self.config, bias)


def main() -> None:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_moe_router.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS362_MOE_ROUTER_OK")


if __name__ == "__main__":
    main()
