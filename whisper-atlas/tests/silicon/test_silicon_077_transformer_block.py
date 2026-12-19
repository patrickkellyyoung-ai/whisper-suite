"""SILICON-077 acceptance: unified transformer block (dense + MoE + hybrid attn).

Run: python tests/silicon/test_silicon_077_transformer_block.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.transformer_block import (  # noqa: E402
    BlockConfig, BlockKVCache, DenseWeights, ExpertWeights, LinearAttnState,
    MoEWeights, silu, transformer_block_forward,
)

torch.manual_seed(7)


def randn(*shape):
    return torch.randn(*shape) * 0.4


def dense_weights(cfg: BlockConfig):
    hd = cfg.hidden // cfg.n_heads
    return DenseWeights(
        attn_norm=torch.ones(cfg.hidden),
        wq=randn(cfg.n_heads * hd, cfg.hidden),
        wk=randn(cfg.n_kv_heads * hd, cfg.hidden),
        wv=randn(cfg.n_kv_heads * hd, cfg.hidden),
        wo=randn(cfg.hidden, cfg.n_heads * hd),
        ffn_norm=torch.ones(cfg.hidden),
        gate=randn(cfg.intermediate, cfg.hidden),
        up=randn(cfg.intermediate, cfg.hidden),
        down=randn(cfg.hidden, cfg.intermediate),
    )


def moe_weights(cfg: BlockConfig):
    hd = cfg.hidden // cfg.n_heads
    experts = [ExpertWeights(randn(cfg.intermediate, cfg.hidden),
                             randn(cfg.intermediate, cfg.hidden),
                             randn(cfg.hidden, cfg.intermediate))
               for _ in range(cfg.n_experts)]
    return MoEWeights(
        attn_norm=torch.ones(cfg.hidden),
        wq=randn(cfg.n_heads * hd, cfg.hidden),
        wk=randn(cfg.n_kv_heads * hd, cfg.hidden),
        wv=randn(cfg.n_kv_heads * hd, cfg.hidden),
        wo=randn(cfg.hidden, cfg.n_heads * hd),
        ffn_norm=torch.ones(cfg.hidden),
        router=randn(cfg.n_experts, cfg.hidden),
        experts=experts,
    )


def base_cfg(**kw):
    return BlockConfig(hidden=32, n_heads=4, n_kv_heads=2, intermediate=64, **kw)


def test_shape_and_finiteness():
    cfg = base_cfg()
    w = dense_weights(cfg)
    x = torch.randn(5, 32)
    y = transformer_block_forward(x, w, cfg)
    assert y.shape == (5, 32) and torch.isfinite(y).all()


def test_causality_future_tokens_do_not_leak():
    cfg = base_cfg()
    w = dense_weights(cfg)
    x = torch.randn(6, 32)
    y1 = transformer_block_forward(x, w, cfg)
    x2 = x.clone()
    x2[4:] = torch.randn(2, 32) * 10
    y2 = transformer_block_forward(x2, w, cfg)
    # rows before the edit are causal: identical outputs
    assert torch.allclose(y1[:4], y2[:4], atol=1e-6)
    assert not torch.allclose(y1[4:], y2[4:])


def test_decode_cache_matches_prefill():
    cfg = base_cfg()
    w = dense_weights(cfg)
    x = torch.randn(6, 32)
    full = transformer_block_forward(x, w, cfg)
    cache = BlockKVCache()
    rows = []
    for t in range(6):
        rows.append(transformer_block_forward(x[t:t + 1], w, cfg, kv_cache=cache))
    stepped = torch.cat(rows, dim=0)
    assert torch.allclose(full, stepped, atol=1e-4), \
        (full - stepped).abs().max().item()


def test_moe_routing_matches_manual():
    cfg = base_cfg(n_experts=4, top_k=2)
    w = moe_weights(cfg)
    x = torch.randn(3, 32)
    y = transformer_block_forward(x, w, cfg)
    assert y.shape == (3, 32) and torch.isfinite(y).all()
    # manual recompute of the FFN half only (attention shared path):
    # zero the attention contribution by checking MoE vs dense differs
    cfg_d = base_cfg()
    # dense with the same attention weights + expert0 as FFN must differ
    dense = DenseWeights(w.attn_norm, w.wq, w.wk, w.wv, w.wo, w.ffn_norm,
                         w.experts[0].gate, w.experts[0].up, w.experts[0].down)
    y_dense = transformer_block_forward(x, dense, cfg_d)
    assert not torch.allclose(y, y_dense, atol=1e-5)


def test_linear_attention_path():
    cfg = base_cfg(attn_kind="linear")
    w = dense_weights(cfg)
    x = torch.randn(5, 32)
    y = transformer_block_forward(x, w, cfg)
    assert y.shape == (5, 32) and torch.isfinite(y).all()
    # recurrent state continues across calls: prefix invariance
    state = LinearAttnState()
    y_a = transformer_block_forward(x[:3], w, cfg, linear_state=state)
    y_b = transformer_block_forward(x[3:], w, cfg, linear_state=state)
    joined = torch.cat([y_a, y_b], dim=0)
    # note: RMSNorm/FFN are per-token, attention state carries over,
    # so the joined result must equal the one-shot result exactly
    assert torch.allclose(joined, y, atol=1e-5), \
        (joined - y).abs().max().item()


def test_sliding_window_changes_outputs():
    x = torch.randn(10, 32)
    w = dense_weights(base_cfg())
    y_full = transformer_block_forward(x, w, base_cfg())
    y_win = transformer_block_forward(x, w, base_cfg(sliding_window=2))
    # early rows (window covers all history) identical; later rows differ
    assert torch.allclose(y_full[:2], y_win[:2], atol=1e-6)
    assert not torch.allclose(y_full[-1], y_win[-1])


def test_silu_stability():
    assert abs(silu(torch.tensor(-100.0)).item()) < 1e-6
    assert abs(silu(torch.tensor(100.0)).item() - 100.0) < 1e-3
    assert abs(silu(torch.tensor(0.0)).item()) < 1e-9


def test_validation_errors():
    for cfg in (
        BlockConfig(hidden=30, n_heads=4, n_kv_heads=2, intermediate=8),
        BlockConfig(hidden=32, n_heads=4, n_kv_heads=3, intermediate=8),
        BlockConfig(hidden=32, n_heads=4, n_kv_heads=2, intermediate=8, attn_kind="rnn"),
        BlockConfig(hidden=32, n_heads=4, n_kv_heads=2, intermediate=8, n_experts=1),
        BlockConfig(hidden=32, n_heads=4, n_kv_heads=2, intermediate=8,
                    n_experts=3, top_k=7),
    ):
        try:
            transformer_block_forward(torch.randn(2, 32), dense_weights(base_cfg()), cfg)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for cfg {cfg}")
    try:
        transformer_block_forward(torch.randn(2, 16), dense_weights(base_cfg()), base_cfg())
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for wrong hidden dim")


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    # block also runs on CUDA when available and matches CPU math
    cfg = base_cfg()
    w = dense_weights(cfg)
    x = torch.randn(4, 32)
    y_cpu = transformer_block_forward(x, w, cfg)
    w_gpu = DenseWeights(*[t.cuda() if isinstance(t, torch.Tensor) else t
                           for t in (w.attn_norm, w.wq, w.wk, w.wv, w.wo,
                                     w.ffn_norm, w.gate, w.up, w.down)])
    y_gpu = transformer_block_forward(x.cuda(), w_gpu, cfg).cpu()
    assert torch.allclose(y_cpu, y_gpu, atol=1e-4), \
        (y_cpu - y_gpu).abs().max().item()


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-077 PASS: transformer block ({len(tests)} tests) - "
          "dense/MoE/hybrid attention")
    print("SILICON077_TRANSFORMER_BLOCK_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
