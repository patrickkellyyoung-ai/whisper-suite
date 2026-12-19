"""Tests for ATLAS3-066-R2 Qwen-MoE native forward pass runner."""
import os
import sys
import unittest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from atlas.native.runtime.runner_qwen_moe import QwenMoEConfig, QwenMoERunner, rms_norm


class TestQwenMoERunner(unittest.TestCase):
    def test_forward_and_generate_deterministic(self) -> None:
        cfg = QwenMoEConfig(vocab_size=64, hidden_size=32, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, intermediate_size=48, num_experts=4, num_experts_per_tok=2)
        runner = QwenMoERunner(cfg, seed=7)

        logits = runner.forward_token(5, pos=0)
        self.assertEqual(logits.shape, (64,))
        self.assertTrue(np.all(np.isfinite(logits)))

        out1 = runner.generate([1, 2, 3], max_new_tokens=5)
        out2 = runner.generate([1, 2, 3], max_new_tokens=5)
        self.assertEqual(len(out1), 5)
        self.assertEqual(out1, out2)

    def test_rms_norm_and_bounds(self) -> None:
        x = np.array([3.0, 4.0], dtype=np.float32)
        w = np.ones(2, dtype=np.float32)
        y = rms_norm(x, w)
        self.assertAlmostEqual(float(np.sqrt(np.mean(y * y))), 1.0, places=5)

        runner = QwenMoERunner(QwenMoEConfig(vocab_size=16))
        with self.assertRaises(ValueError):
            runner.forward_token(99, pos=0)
        with self.assertRaises(ValueError):
            runner.generate([], max_new_tokens=2)


if __name__ == "__main__":
    res = unittest.main(exit=False)
    if res.result.wasSuccessful():
        print("PASS: ATLAS3-066-R2 runner_qwen_moe.py forward pass and generation tests passed.")
    else:
        sys.exit(1)
