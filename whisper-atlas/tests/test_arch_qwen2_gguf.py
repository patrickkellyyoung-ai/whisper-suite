"""Tests for ATLAS-385 (atlas/arch/qwen2_gguf.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.arch.qwen2_gguf import Qwen2DenseBlock, Qwen2MoEBlock


def test_qwen2_dense_and_moe_forward() -> None:
    torch.manual_seed(7)
    x = torch.randn(2, 5, 32)

    dense = Qwen2DenseBlock(hidden_dim=32, intermediate_dim=64)
    assert dense.q_proj.bias is not None
    assert dense.k_proj.bias is not None
    assert dense.v_proj.bias is not None
    y_dense = dense(x)
    assert y_dense.shape == x.shape
    assert torch.isfinite(y_dense).all()

    moe = Qwen2MoEBlock(hidden_dim=32, intermediate_dim=64, shared_intermediate_dim=64, num_experts=8, top_k=2)
    y_moe = moe(x)
    assert y_moe.shape == x.shape
    assert torch.isfinite(y_moe).all()


if __name__ == "__main__":
    test_qwen2_dense_and_moe_forward()
    print("ATLAS-385 PASS: Qwen2 dense (QKV biases) and Qwen2-MoE forward verified")