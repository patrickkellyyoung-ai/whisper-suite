"""Combine sparse routed experts with an always-on, optionally gated shared FFN."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Sequence

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.config import MoEConfig
from atlas.moe.dispatch import dispatch_tokens
from atlas.moe.router import route_experts


def combine_experts(
    hidden: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
    routed_experts: Sequence[Callable[[torch.Tensor], torch.Tensor]],
    shared_expert: Callable[[torch.Tensor], torch.Tensor] | None = None,
    shared_gate: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Compute routed sum + shared(hidden) * sigmoid(shared_gate(hidden)).

    Without a shared gate the shared contribution is unscaled. ``shared_gate``
    returns logits, not probabilities, with exactly one scalar per token.
    """
    if shared_gate is not None and shared_expert is None:
        raise ValueError("a shared gate requires a shared expert")
    if shared_expert is not None and not callable(shared_expert):
        raise TypeError("shared expert must be callable")
    if shared_gate is not None and not callable(shared_gate):
        raise TypeError("shared gate must be callable")
    routed = dispatch_tokens(hidden, indices, weights, routed_experts)
    if shared_expert is None:
        return routed
    shared = shared_expert(hidden)
    if not isinstance(shared, torch.Tensor) or shared.shape != hidden.shape:
        raise ValueError("shared expert output must preserve hidden shape")
    if shared.dtype != hidden.dtype or shared.device != hidden.device:
        raise ValueError("shared expert output must preserve hidden dtype and device")
    if not torch.isfinite(shared).all():
        raise ValueError("shared expert output must be finite")
    dtype = torch.float32 if hidden.dtype in (torch.float16, torch.bfloat16) else hidden.dtype
    contribution = shared.to(dtype)
    if shared_gate is not None:
        logits = shared_gate(hidden)
        if not isinstance(logits, torch.Tensor) or logits.shape != (*hidden.shape[:-1], 1):
            raise ValueError("shared gate must return one logit per token, with a trailing singleton axis")
        if not logits.is_floating_point() or logits.device != hidden.device:
            raise ValueError("shared gate logits must be floating point on the hidden device")
        if not torch.isfinite(logits).all():
            raise ValueError("shared gate logits must be finite")
        contribution = contribution * torch.sigmoid(logits.to(dtype))
    output = (routed.to(dtype) + contribution).to(hidden.dtype)
    if not torch.isfinite(output).all():
        raise ValueError("combined shared and routed output overflowed")
    return output


class SharedExpertMoE(nn.Module):
    """Qwen2MoE/DeepSeek combiner using the common router and batched dispatcher.

    ``shared_expert`` may be a fused wider FFN representing all configured
    shared experts, as in DeepSeek; its output still matches the hidden width.
    """
    def __init__(self, config: MoEConfig, gate: nn.Module, experts: Sequence[nn.Module],
                 shared_expert: nn.Module | None = None, shared_gate: nn.Module | None = None,
                 correction_bias: torch.Tensor | None = None):
        super().__init__()
        if not isinstance(config, MoEConfig):
            raise TypeError("config must be a MoEConfig")
        if not isinstance(gate, nn.Module) or len(experts) != config.num_experts:
            raise ValueError("router gate and exact configured routed expert count are required")
        if any(not isinstance(expert, nn.Module) for expert in experts):
            raise TypeError("routed experts must be torch modules")
        if bool(config.shared_experts) != (shared_expert is not None):
            raise ValueError("shared expert presence must match MoEConfig")
        if shared_expert is not None and not isinstance(shared_expert, nn.Module):
            raise TypeError("shared expert must be a torch module")
        if shared_gate is not None and (not isinstance(shared_gate, nn.Module) or shared_expert is None):
            raise ValueError("shared gate must be a torch module with a shared expert")
        self.config = config
        self.gate = gate
        self.experts = nn.ModuleList(experts)
        self.shared_expert = shared_expert
        self.shared_gate = shared_gate
        self.register_buffer("correction_bias", correction_bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        indices, weights = route_experts(self.gate(hidden), self.config, self.correction_bias)
        return combine_experts(hidden, indices, weights, self.experts,
                               self.shared_expert, self.shared_gate)


def main() -> None:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_moe_shared_expert.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS365_SHARED_EXPERT_OK")


if __name__ == "__main__":
    main()
