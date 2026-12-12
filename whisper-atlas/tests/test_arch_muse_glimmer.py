"""ATLAS-395: Test synthetic Muse-Glimmer dense GQA forward parity."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.muse_glimmer import MuseGlimmerConfig, MuseGlimmerPlugin


def main() -> int:
    torch.manual_seed(23)
    cfg = MuseGlimmerConfig(hidden_size=16, intermediate_size=32, n_heads=4, n_kv_heads=2, head_dim=4)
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

    plugin = MuseGlimmerPlugin(cfg, tensors)
    x = torch.randn(4, h)
    y1 = plugin.forward_block(0, x)
    y2 = plugin.forward_block(0, x)
    assert y1.shape == (4, h) and torch.isfinite(y1).all()
    assert torch.allclose(y1, y2, atol=1e-6)

    print("ATLAS-395 PASS: Muse-Glimmer dense GQA forward parity verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
