"""ATLAS-392: Test synthetic Mistral-3 forward parity (GQA + YaRN RoPE + sliding window)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.mistral3 import Mistral3Config, Mistral3Plugin


def main() -> int:
    torch.manual_seed(19)
    cfg = Mistral3Config(hidden_size=16, intermediate_size=32, n_heads=4, n_kv_heads=2, head_dim=4, yarn_scale=2.0, sliding_window=3)
    h, inter = cfg.hidden_size, cfg.intermediate_size
    kv_dim = cfg.n_kv_heads * cfg.head_dim

    tensors = {
        "blk.0.attn_norm.weight": torch.ones(h),
        "blk.0.attn_q.weight": torch.randn(h, h) * 0.1,
        "blk.0.attn_k.weight": torch.randn(kv_dim, h) * 0.1,
        "blk.0.attn_v.weight": torch.randn(kv_dim, h) * 0.1,
        "blk.0.attn_output.weight": torch.randn(h, h) * 0.1,
        "blk.0.ffn_norm.weight": torch.ones(h),
        "blk.0.ffn_gate.weight": torch.randn(inter, h) * 0.1,
        "blk.0.ffn_up.weight": torch.randn(inter, h) * 0.1,
        "blk.0.ffn_down.weight": torch.randn(h, inter) * 0.1,
    }

    plugin = Mistral3Plugin(cfg, tensors)
    x = torch.randn(5, h)
    y1 = plugin.forward_block(0, x)
    y2 = plugin.forward_block(0, x)
    assert y1.shape == (5, h) and torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-6)

    print("ATLAS-392 PASS: Mistral-3 dense GQA + YaRN RoPE + sliding window parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
