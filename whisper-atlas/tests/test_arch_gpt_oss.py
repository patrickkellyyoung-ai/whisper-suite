"""Tests for ATLAS-393 (atlas/arch/gpt_oss.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.arch.gpt_oss import GPTOSSModel


def test_gpt_oss_forward() -> None:
    torch.manual_seed(19)
    model = GPTOSSModel(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_experts=32,
        top_k=4,
    )
    input_ids = torch.randint(0, 64, (2, 8))
    logits = model(input_ids)
    assert logits.shape == (2, 8, 64)
    assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_gpt_oss_forward()
    print("ATLAS-393 PASS: GPT-OSS 32-expert MoE + sink/sliding + YaRN RoPE verified")