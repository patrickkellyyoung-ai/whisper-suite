"""Tests for Full Phi-3 / Phi-4 Native Forward Pass Runner (ATLAS3-068-R2)."""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas.native.runtime.runner_phi import PhiConfig, PhiNativeRunner


def test_phi_forward_pass():
    cfg = PhiConfig(vocab_size=32, hidden_size=16, num_layers=2, num_heads=4, num_kv_heads=2, intermediate_size=32)
    runner = PhiNativeRunner(cfg)

    logits0 = runner.forward_token(3, pos=0)
    assert len(logits0) == cfg.vocab_size
    assert all(math.isfinite(v) for v in logits0)

    logits1 = runner.forward_token(7, pos=1)
    assert len(logits1) == cfg.vocab_size
    assert len(runner.kv_cache[0][0]) == 2, "KV cache should hold 2 tokens"

    runner.reset_cache()
    assert len(runner.kv_cache[0][0]) == 0


if __name__ == "__main__":
    test_phi_forward_pass()
    print("ATLAS3-068-R2_PASS: all runner_phi tests passed")
