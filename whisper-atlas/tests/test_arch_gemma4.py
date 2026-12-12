"""Tests for ATLAS-391 (atlas/arch/gemma4.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.arch.gemma4 import Gemma4MoEModel


def test_gemma4_moe_forward() -> None:
    torch.manual_seed(11)
    model = Gemma4MoEModel(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_experts=128,
        top_k=4,
    )
    input_ids = torch.randint(0, 64, (2, 6))
    logits = model(input_ids)
    assert logits.shape == (2, 6, 64)
    assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_gemma4_moe_forward()
    print("ATLAS-391 PASS: Gemma-4 128-expert GeGLU MoE forward pass verified")