"""Tests for the GPU MoE router and load-balance scorer against the CPU reference."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import moe_router_gpu as M  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def test_softmax_rows_sum_to_one(self):
        rng = np.random.default_rng(1)
        probs, _, _, _ = M.router_reference(rng.standard_normal((5, 6)), k=2)
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0, atol=1e-6))

    def test_topk_picks_largest_logits(self):
        logits = np.array([[0.1, 3.0, 2.0, -1.0]], dtype=np.float32)
        _, idx, w, _ = M.router_reference(logits, k=2)
        self.assertEqual(idx[0].tolist(), [1, 2])
        self.assertAlmostEqual(float(w.sum()), 1.0, places=6)

    def test_sigmoid_mode_scores_are_independent_of_other_experts(self):
        a = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
        b = np.array([[1.0, 5.0, -5.0]], dtype=np.float32)
        pa, _, _, _ = M.router_reference(a, k=1, mode=M.MODE_SIGMOID)
        pb, _, _, _ = M.router_reference(b, k=1, mode=M.MODE_SIGMOID)
        self.assertAlmostEqual(float(pa[0, 0]), float(pb[0, 0]), places=6)

    def test_balanced_routing_has_aux_one(self):
        # 4 experts, 4 tokens, each token prefers a different expert with k=1 -> perfectly balanced
        logits = np.eye(4, dtype=np.float32) * 10.0
        _, _, _, aux = M.router_reference(logits, k=1)
        self.assertAlmostEqual(aux, 1.0, places=5)

    def test_collapsed_routing_has_high_aux(self):
        logits = np.tile(np.array([[10.0, 0.0, 0.0, 0.0]], dtype=np.float32), (8, 1))
        _, _, _, aux = M.router_reference(logits, k=1)
        self.assertGreater(aux, 3.5)


class GpuRouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gpu = M.MoeRouterGpu()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_softmax_top2_matches_reference(self):
        rng = np.random.default_rng(0)
        logits = rng.standard_normal((32, 8)).astype(np.float32) * 2.0
        probs, idx, w = self.gpu.route(logits, k=2)
        ref_p, ref_i, ref_w, _ = M.router_reference(logits, k=2)
        self.assertTrue(np.array_equal(idx, ref_i))
        self.assertTrue(np.allclose(probs, ref_p, atol=1e-5))
        self.assertTrue(np.allclose(w, ref_w, atol=1e-5))

    def test_sigmoid_mode_matches_reference(self):
        rng = np.random.default_rng(7)
        logits = rng.standard_normal((10, 16)).astype(np.float32)
        probs, idx, w = self.gpu.route(logits, k=4, mode=M.MODE_SIGMOID)
        ref_p, ref_i, ref_w, _ = M.router_reference(logits, k=4, mode=M.MODE_SIGMOID)
        self.assertTrue(np.allclose(probs, ref_p, atol=1e-5))
        self.assertTrue(np.array_equal(idx, ref_i))
        self.assertTrue(np.allclose(w, ref_w, atol=1e-5))

    def test_weights_renormalised_over_selected(self):
        rng = np.random.default_rng(8)
        logits = rng.standard_normal((6, 12)).astype(np.float32)
        _, _, w = self.gpu.route(logits, k=3)
        self.assertTrue(np.allclose(w.sum(axis=1), 1.0, atol=1e-5))

    def test_k_equals_experts_selects_all(self):
        logits = np.array([[0.3, -1.0, 2.0]], dtype=np.float32)
        _, idx, _ = self.gpu.route(logits, k=3)
        self.assertEqual(sorted(idx[0].tolist()), [0, 1, 2])

    def test_load_balance_matches_reference(self):
        rng = np.random.default_rng(3)
        logits = rng.standard_normal((32, 8)).astype(np.float32) * 2.0
        probs, idx, _ = self.gpu.route(logits, k=2)
        aux = self.gpu.balance(probs, idx, k=2)
        _, _, _, ref_aux = M.router_reference(logits, k=2)
        self.assertAlmostEqual(aux, ref_aux, places=4)

    def test_validation(self):
        logits = np.zeros((2, 4), dtype=np.float32)
        with self.assertRaises(ValueError):
            self.gpu.route(logits, k=5)
        with self.assertRaises(ValueError):
            self.gpu.route(logits, k=0)
        with self.assertRaises(ValueError):
            self.gpu.route(np.zeros((2, 65), dtype=np.float32), k=1)
        with self.assertRaises(ValueError):
            self.gpu.route(logits, k=1, mode=5)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (ReferenceTests, GpuRouterTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("MOE_ROUTER_GPU_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
