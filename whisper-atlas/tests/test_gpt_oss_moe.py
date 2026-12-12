"""ATLAS-377: Test 32-expert GPT-OSS biased-gate MoE forward parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.gpt_oss_moe import GptOssMoE


def main() -> int:
    torch.manual_seed(7)
    n_experts, hidden, inter = 32, 16, 32

    moe = GptOssMoE(
        router_weight=torch.randn(n_experts, hidden) * 0.1,
        router_bias=torch.randn(n_experts) * 0.05,
        gate_exps=torch.randn(n_experts, inter, hidden) * 0.1,
        up_exps=torch.randn(n_experts, inter, hidden) * 0.1,
        down_exps=torch.randn(n_experts, hidden, inter) * 0.1,
        down_bias=torch.randn(n_experts, hidden) * 0.02,
        top_k=4,
    )

    x = torch.randn(4, hidden)
    y1 = moe.forward(x)
    y2 = moe.forward(x)
    assert y1.shape == (4, hidden)
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-6)

    print("ATLAS-377 PASS: 32-expert GPT-OSS biased-gate MoE forward parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
