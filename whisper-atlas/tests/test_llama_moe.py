"""Tests for ATLAS-376 (atlas/moe/llama_moe.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
import torch.nn.functional as F
from atlas.moe.llama_moe import MixtralMoEBlock


def test_llama_moe_8_expert_parity() -> None:
    torch.manual_seed(42)
    block = MixtralMoEBlock(hidden_dim=32, intermediate_dim=64, num_experts=8, top_k=2)
    x = torch.randn(3, 4, 32)
    got = block(x)

    # Explicit reference
    x_flat = x.reshape(-1, 32)
    logits = block.gate(x_flat)
    vals, idx = torch.topk(logits, 2, dim=-1)
    weights = F.softmax(vals, dim=-1)
    ref = torch.zeros_like(x_flat)
    for t in range(x_flat.shape[0]):
        for k in range(2):
            eid = int(idx[t, k].item())
            ref[t] += weights[t, k] * block.experts[eid](x_flat[t : t + 1]).squeeze(0)
    ref = ref.reshape(3, 4, 32)

    max_diff = torch.max(torch.abs(got - ref)).item()
    assert max_diff < 1e-4, f"MixtralMoEBlock max_diff={max_diff} exceeded 1e-4"


if __name__ == "__main__":
    test_llama_moe_8_expert_parity()
    print("ATLAS-376 PASS: 8-expert Mixtral/Llama MoE matches reference within 1e-4")