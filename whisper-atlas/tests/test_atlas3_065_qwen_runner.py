"""ATLAS3-065-R2 acceptance: Full Qwen-2.5 / Qwen-3 / Qwen-3.5 native forward pass runner."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atlas" / "native" / "runtime"))

import numpy as np
from runner_qwen_moe import QwenMoEConfig, QwenMoERunner, rms_norm, silu, softmax, apply_rope


def test_rms_norm():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    w = np.ones(3, dtype=np.float32)
    out = rms_norm(x, w)
    assert out.shape == x.shape
    assert np.allclose(out, x / np.sqrt(np.mean(x * x) + 1e-6))


def test_silu():
    x = np.array([0.0, 1.0, -1.0], dtype=np.float32)
    out = silu(x)
    assert out.shape == x.shape
    assert out[0] == 0.0  # silu(0) = 0


def test_softmax():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    out = softmax(x)
    assert np.allclose(out.sum(), 1.0)
    assert out[2] > out[1] > out[0]


def test_apply_rope():
    vec = np.random.randn(4, 16).astype(np.float32)
    out = apply_rope(vec, pos=0)
    assert out.shape == vec.shape
    out2 = apply_rope(vec, pos=1)
    assert not np.allclose(out, out2)


def test_qwen_moe_runner_init():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    assert runner.cfg == cfg
    assert len(runner.kv_cache) == cfg.num_layers


def test_forward_token():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    logits = runner.forward_token(token_id=5, pos=0)
    assert logits.shape == (cfg.vocab_size,)
    assert np.all(np.isfinite(logits))


def test_generate():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    prompt = [1, 2, 3]
    generated = runner.generate(prompt, max_new_tokens=5)
    assert len(generated) == 5
    assert all(0 <= t < cfg.vocab_size for t in generated)


def test_generate_empty_prompt_raises():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    try:
        runner.generate([], max_new_tokens=5)
        assert False, "should have raised"
    except ValueError:
        pass


def test_forward_token_out_of_range_raises():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    try:
        runner.forward_token(token_id=999, pos=0)
        assert False, "should have raised"
    except ValueError:
        pass


def test_reset_cache():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    runner.forward_token(1, 0)
    assert len(runner.kv_cache[0][0]) > 0
    runner.reset_cache()
    assert len(runner.kv_cache[0][0]) == 0


def test_moe_ffn_deterministic():
    cfg = QwenMoEConfig()
    runner = QwenMoERunner(cfg)
    x = np.random.randn(cfg.hidden_size).astype(np.float32)
    out1 = runner._moe_ffn(x, 0)
    out2 = runner._moe_ffn(x, 0)
    assert np.allclose(out1, out2)


def main():
    test_rms_norm()
    test_silu()
    test_softmax()
    test_apply_rope()
    test_qwen_moe_runner_init()
    test_forward_token()
    test_generate()
    test_generate_empty_prompt_raises()
    test_forward_token_out_of_range_raises()
    test_reset_cache()
    test_moe_ffn_deterministic()
    print("ATLAS3-065-R2_OK: Qwen-MoE native forward pass runner verified")


if __name__ == "__main__":
    main()