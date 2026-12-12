"""Tests for ATLAS-397 (atlas/arch/linear_attn.py)."""

import sys
sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas")

import torch
from atlas.arch.linear_attn import GatedDeltaNetLayer


def test_linear_attn_recurrent_vs_sequence_parity() -> None:
    torch.manual_seed(31)
    layer = GatedDeltaNetLayer(hidden_dim=16)
    x = torch.randn(2, 7, 16)

    y_seq = layer.forward_sequence(x)
    y_rec, state = layer.forward_recurrent(x)

    assert y_seq.shape == y_rec.shape == (2, 7, 16)
    assert state.shape == (2, 16, 16)
    max_diff = torch.max(torch.abs(y_seq - y_rec)).item()
    assert max_diff < 1e-5, f"Recurrent vs full-sequence max_diff={max_diff} exceeded 1e-5"


if __name__ == "__main__":
    test_linear_attn_recurrent_vs_sequence_parity()
    print("ATLAS-397 PASS: GatedDeltaNet recurrent state matches full-sequence within 1e-5")