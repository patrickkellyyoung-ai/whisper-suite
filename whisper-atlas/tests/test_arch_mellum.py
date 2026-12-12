"""Tests for ATLAS-394 (atlas/arch/mellum.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.arch.mellum import Mellum2Model, mellum_gguf_tensor_map


def test_mellum2_forward_and_tensor_map() -> None:
    tmap = mellum_gguf_tensor_map(0)
    assert tmap["ffn_gate_inp"] == "blk.0.ffn_gate_inp.weight"
    assert tmap["ffn_down_exps"] == "blk.0.ffn_down_exps.weight"

    torch.manual_seed(23)
    model = Mellum2Model(
        vocab_size=64,
        hidden_dim=32,
        intermediate_dim=64,
        num_layers=2,
        num_experts=64,
        top_k=4,
    )
    input_ids = torch.randint(0, 64, (2, 6))
    logits = model(input_ids)
    assert logits.shape == (2, 6, 64)
    assert torch.isfinite(logits).all()


if __name__ == "__main__":
    test_mellum2_forward_and_tensor_map()
    print("ATLAS-394 PASS: Mellum2 64-expert MoE forward & blk.* mapping verified")