"""Numerical tests for architecture-specific DeepSeek and Phi layer runners."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.deepseek2 import DeepSeekV2Config
from atlas.silicon.models.deepseek_phi_runner import (
    DeepSeekPhiRunnerError, PhiLayerConfig, dispatch_layer,
)


def phi_fixture(seed: int = 940) -> tuple[PhiLayerConfig, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    h, heads, kv_heads, ff = 16, 4, 2, 24
    cfg = PhiLayerConfig(hidden_size=h, intermediate_size=ff,
                         num_attention_heads=heads, num_key_value_heads=kv_heads,
                         rope_dim=2)
    tensors = {"attn_norm": torch.ones(h), "q": torch.randn(h, h, generator=gen) * 0.08,
               "k": torch.randn(h // heads * kv_heads, h, generator=gen) * 0.08,
               "v": torch.randn(h // heads * kv_heads, h, generator=gen) * 0.08,
               "o": torch.randn(h, h, generator=gen) * 0.08, "ffn_norm": torch.ones(h),
               "gate": torch.randn(ff, h, generator=gen) * 0.08,
               "up": torch.randn(ff, h, generator=gen) * 0.08,
               "down": torch.randn(h, ff, generator=gen) * 0.08,
               "q_bias": torch.randn(h, generator=gen) * 0.01}
    return cfg, tensors


def deepseek_fixture(seed: int = 941) -> tuple[DeepSeekV2Config, dict[str, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    h, rank, ff, experts = 16, 8, 20, 4
    cfg = DeepSeekV2Config(hidden_size=h, kv_lora_rank=rank, n_heads=2, head_dim=8,
                           n_layers=1, first_k_dense_replace=0, n_experts=experts, top_k=2)
    tensors = {
        "blk.0.attn_norm.weight": torch.ones(h),
        "blk.0.attn_q.weight": torch.randn(h, h, generator=gen) * 0.05,
        "blk.0.attn_kv_a_mqa.weight": torch.randn(rank, h, generator=gen) * 0.05,
        "blk.0.attn_kv_b.weight": torch.randn(2 * h, rank, generator=gen) * 0.05,
        "blk.0.attn_output.weight": torch.randn(h, h, generator=gen) * 0.05,
        "blk.0.ffn_norm.weight": torch.ones(h),
        "blk.0.ffn_gate_inp.weight": torch.randn(experts, h, generator=gen) * 0.05,
        "blk.0.ffn_gate_exps.weight": torch.randn(experts, ff, h, generator=gen) * 0.05,
        "blk.0.ffn_up_exps.weight": torch.randn(experts, ff, h, generator=gen) * 0.05,
        "blk.0.ffn_down_exps.weight": torch.randn(experts, h, ff, generator=gen) * 0.05,
    }
    return cfg, tensors


def test_phi3_dense_layer_executes_partial_rope_and_gqa() -> None:
    cfg, weights = phi_fixture()
    layer = dispatch_layer("phi3", config=cfg, tensors=weights, device="cpu")
    x = torch.randn(5, cfg.hidden_size, generator=torch.Generator().manual_seed(942))
    y = layer.forward(x, position_offset=17)
    assert y.shape == x.shape and torch.isfinite(y).all()
    assert not torch.equal(y, x)


def test_deepseek_v2_mla_and_routed_ffn_layer_executes() -> None:
    cfg, weights = deepseek_fixture()
    layer = dispatch_layer("deepseek-v2", config=cfg, tensors=weights, device="cpu")
    x = torch.randn(3, cfg.hidden_size, generator=torch.Generator().manual_seed(943))
    y = layer.forward(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_phi_layer_cuda_matches_cpu() -> None:
    cfg, weights = phi_fixture(seed=944)
    x = torch.randn(4, cfg.hidden_size, generator=torch.Generator().manual_seed(945))
    cpu = dispatch_layer("phi4", config=cfg, tensors=weights, device="cpu").forward(x)
    gpu = dispatch_layer("phi4", config=cfg, tensors=weights, device="cuda:0").forward(x.cuda()).cpu()
    torch.testing.assert_close(gpu, cpu, rtol=2e-5, atol=2e-5)


def test_validation_rejects_bad_architecture_shapes_and_rope() -> None:
    cfg, weights = phi_fixture()
    weights["q"] = torch.ones(2, 3)
    with pytest.raises(DeepSeekPhiRunnerError, match="q must have shape"):
        dispatch_layer("phi3", config=cfg, tensors=weights)
    with pytest.raises(DeepSeekPhiRunnerError, match="unsupported architecture"):
        dispatch_layer("llama", config=cfg, tensors=weights)
    with pytest.raises(DeepSeekPhiRunnerError, match="rope_dim"):
        PhiLayerConfig(16, 24, 4, 2, rope_dim=3).validate()


def main() -> int:
    result = pytest.main([__file__, "-q", "-s", "-p", "no:cacheprovider"])
    if result != pytest.ExitCode.OK:
        return int(result)
    print("SILICON-094 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
