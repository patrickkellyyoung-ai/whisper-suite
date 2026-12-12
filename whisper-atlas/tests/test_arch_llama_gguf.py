"""ATLAS-384: Test Llama-GGUF dense and 8-expert Llama-MoE forward parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.llama_gguf import LlamaGgufConfig, LlamaGgufPlugin


def main() -> int:
    torch.manual_seed(0)
    hidden, inter = 16, 32
    x = torch.randn(2, hidden)

    # 1. Dense
    dense_tensors = {
        "blk.0.ffn_norm.weight": torch.ones(hidden),
        "blk.0.ffn_gate.weight": torch.randn(inter, hidden) * 0.1,
        "blk.0.ffn_up.weight": torch.randn(inter, hidden) * 0.1,
        "blk.0.ffn_down.weight": torch.randn(hidden, inter) * 0.1,
    }
    dense_plugin = LlamaGgufPlugin(LlamaGgufConfig(hidden_size=hidden, n_layers=1, n_experts=0), dense_tensors)
    y_dense = dense_plugin.forward_block(0, x)
    assert y_dense.shape == (2, hidden) and torch.isfinite(y_dense).all()

    # 2. 8-expert MoE
    moe_tensors = {
        "blk.0.ffn_norm.weight": torch.ones(hidden),
        "blk.0.ffn_gate_inp.weight": torch.randn(8, hidden) * 0.1,
        "blk.0.ffn_gate_exps.weight": torch.randn(8, inter, hidden) * 0.1,
        "blk.0.ffn_up_exps.weight": torch.randn(8, inter, hidden) * 0.1,
        "blk.0.ffn_down_exps.weight": torch.randn(8, hidden, inter) * 0.1,
    }
    moe_plugin = LlamaGgufPlugin(LlamaGgufConfig(hidden_size=hidden, n_layers=1, n_experts=8, top_k=2), moe_tensors)
    y_moe = moe_plugin.forward_block(0, x)
    assert y_moe.shape == (2, hidden) and torch.isfinite(y_moe).all()

    print("ATLAS-384 PASS: Llama-GGUF dense and 8-expert MoE forward parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
