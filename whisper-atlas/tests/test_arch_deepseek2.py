"""ATLAS-389: Test synthetic DeepSeek-V2-Lite forward pass (MLA + dense layer 0 + 64-expert MoE layer 1)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.deepseek2 import DeepSeekV2Config, DeepSeekV2LitePlugin


def main() -> int:
    torch.manual_seed(11)
    cfg = DeepSeekV2Config(hidden_size=16, kv_lora_rank=8, n_heads=2, head_dim=8, n_layers=2, n_experts=64, top_k=6)
    h, r, inter = cfg.hidden_size, cfg.kv_lora_rank, 16

    tensors = {
        "blk.0.attn_norm.weight": torch.ones(h),
        "blk.0.attn_q.weight": torch.randn(h, h) * 0.1,
        "blk.0.attn_kv_a_mqa.weight": torch.randn(r, h) * 0.1,
        "blk.0.attn_kv_b.weight": torch.randn(2 * h, r) * 0.1,
        "blk.0.attn_output.weight": torch.randn(h, h) * 0.1,
        "blk.0.ffn_norm.weight": torch.ones(h),
        "blk.0.ffn_gate.weight": torch.randn(inter, h) * 0.1,
        "blk.0.ffn_up.weight": torch.randn(inter, h) * 0.1,
        "blk.0.ffn_down.weight": torch.randn(h, inter) * 0.1,
        "blk.1.attn_norm.weight": torch.ones(h),
        "blk.1.attn_q.weight": torch.randn(h, h) * 0.1,
        "blk.1.attn_kv_a_mqa.weight": torch.randn(r, h) * 0.1,
        "blk.1.attn_kv_b.weight": torch.randn(2 * h, r) * 0.1,
        "blk.1.attn_output.weight": torch.randn(h, h) * 0.1,
        "blk.1.ffn_norm.weight": torch.ones(h),
        "blk.1.ffn_gate_inp.weight": torch.randn(64, h) * 0.1,
        "blk.1.ffn_gate_exps.weight": torch.randn(64, inter, h) * 0.1,
        "blk.1.ffn_up_exps.weight": torch.randn(64, inter, h) * 0.1,
        "blk.1.ffn_down_exps.weight": torch.randn(64, h, inter) * 0.1,
    }

    plugin = DeepSeekV2LitePlugin(cfg, tensors)
    x = torch.randn(3, h)
    out = plugin.forward(x)
    assert out.shape == (3, h) and torch.isfinite(out).all()

    print("ATLAS-389 PASS: DeepSeek-V2-Lite synthetic forward pass (MLA + dense + 64-expert MoE) verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
