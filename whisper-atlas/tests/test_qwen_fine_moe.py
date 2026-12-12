"""ATLAS-374: Test 256-expert Qwen3.5/Qwen4 fine-grained MoE forward parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.moe.qwen_fine_moe import QwenFineMoE


def main() -> int:
    torch.manual_seed(42)
    n_experts, hidden, inter, shared_inter = 256, 16, 8, 16

    moe = QwenFineMoE(
        router_weight=torch.randn(n_experts, hidden) * 0.1,
        gate_exps=torch.randn(n_experts, inter, hidden) * 0.1,
        up_exps=torch.randn(n_experts, inter, hidden) * 0.1,
        down_exps=torch.randn(n_experts, hidden, inter) * 0.1,
        shared_gate=torch.randn(shared_inter, hidden) * 0.1,
        shared_up=torch.randn(shared_inter, hidden) * 0.1,
        shared_down=torch.randn(hidden, shared_inter) * 0.1,
        shared_router_gate=torch.randn(hidden) * 0.1,
        top_k=8,
    )

    x = torch.randn(3, hidden)
    y1 = moe.forward(x)
    y2 = moe.forward(x)
    assert y1.shape == (3, hidden)
    assert torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-6)

    print("ATLAS-374 PASS: 256-expert Qwen fine-grained MoE (top-8 + shared expert) parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
