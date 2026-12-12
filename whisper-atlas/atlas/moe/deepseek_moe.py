"""DeepSeek-V2 group-limited routing, routed scaling and shared FFN adapter."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.config import MoEConfig, from_hf_config
from atlas.moe.router import route_experts
from atlas.moe.shared_expert import SharedExpertMoE


def deepseek_config(metadata: Mapping[str, Any]) -> MoEConfig:
    """Parse HF fields without silently normalizing invalid group/scale values."""
    if not isinstance(metadata, Mapping):
        raise TypeError("DeepSeek metadata must be a mapping")
    method = metadata.get("topk_method", "group_limited_greedy")
    if method not in ("greedy", "group_limited_greedy"):
        raise ValueError(f"unsupported DeepSeek topk_method: {method!r}")
    source = dict(metadata)
    source.setdefault("model_type", "deepseek_v2")
    config = from_hf_config(source)
    if config.arch != "deepseek2":
        raise ValueError("DeepSeek adapter requires a DeepSeek model_type")
    config = replace(config, n_group=source.get("n_group", 1),
                     topk_group=source.get("topk_group", 1),
                     routed_scale=source.get("routed_scaling_factor", 1.0))
    # DeepSeek's unrestricted greedy mode does not apply group masking.
    return replace(config, n_group=1, topk_group=1) if method == "greedy" else config


def deepseek_route(logits: torch.Tensor, config: MoEConfig,
                   correction_bias: torch.Tensor | None = None
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """Group maxima choose topk_group groups; top-k experts stay in those groups."""
    if not isinstance(config, MoEConfig):
        raise TypeError("config must be a MoEConfig")
    if config.arch not in (None, "deepseek2"):
        raise ValueError("DeepSeek routing requires a DeepSeek configuration")
    return route_experts(logits, config, correction_bias)


class DeepSeekMoE(SharedExpertMoE):
    """Execute the actual routed expert modules plus the fused shared expert.

    Scaling applies to the routed path only. The shared module is always-on,
    without a sigmoid gate, matching DeepSeek-V2's shared expert branch.
    """
    def __init__(self, config: MoEConfig | Mapping[str, Any], gate: nn.Module,
                 experts: Sequence[nn.Module], shared_expert: nn.Module | None = None,
                 correction_bias: torch.Tensor | None = None):
        parsed = deepseek_config(config) if isinstance(config, Mapping) else config
        if not isinstance(parsed, MoEConfig):
            raise TypeError("config must be MoEConfig or a metadata mapping")
        if parsed.arch not in (None, "deepseek2"):
            raise ValueError("DeepSeek adapter requires a DeepSeek configuration")
        super().__init__(parsed, gate, experts, shared_expert, correction_bias=correction_bias)

    def route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return deepseek_route(logits, self.config, self.correction_bias)


def main() -> None:
    import unittest

    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_deepseek_moe.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("ATLAS375_DEEPSEEK_MOE_OK")


if __name__ == "__main__":
    main()
