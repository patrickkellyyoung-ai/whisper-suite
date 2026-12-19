"""Tests for the MoE gather-scatter / weighted-combine kernels and the dispatch plan."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import moe_expert_dispatch as D  # noqa: E402


class PlanTests(unittest.TestCase):
    def test_pairs_grouped_by_expert(self):
        idx = np.array([[0, 1], [1, 2], [0, 2]])
        tok, slot_of, counts = D.build_plan(idx, 3)
        self.assertEqual(counts.tolist(), [2, 2, 2])
        # gathered rows: expert 0 first (tokens 0,2), then expert 1 (tokens 0,1), then expert 2 (1,2)
        self.assertEqual(tok.tolist(), [0, 2, 0, 1, 1, 2])
        self.assertEqual(len(set(slot_of.tolist())), 6)

    def test_every_pair_maps_to_its_expert_block(self):
        rng = np.random.default_rng(2)
        idx = np.argsort(rng.standard_normal((20, 6)), axis=1)[:, :2]
        tok, slot_of, counts = D.build_plan(idx, 6)
        offsets = np.concatenate([[0], np.cumsum(counts)])
        for t in range(20):
            for j in range(2):
                s = int(slot_of[t * 2 + j])
                e = int(idx[t, j])
                self.assertTrue(offsets[e] <= s < offsets[e + 1])
                self.assertEqual(int(tok[s]), t)

    def test_capacity_drops_later_pairs(self):
        idx = np.array([[0], [0], [0]])
        tok, slot_of, counts = D.build_plan(idx, 1, capacity=2)
        self.assertEqual(counts.tolist(), [2])
        self.assertEqual(int(slot_of[2]), D.DROPPED)
        self.assertEqual(tok.tolist(), [0, 1])

    def test_index_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            D.build_plan(np.array([[0, 5]]), 4)

    def test_negative_capacity_rejected(self):
        with self.assertRaises(ValueError):
            D.build_plan(np.array([[0]]), 1, capacity=-1)


class ReferenceTests(unittest.TestCase):
    def test_single_expert_unit_weight_is_scaled_identity(self):
        x = np.arange(6, dtype=np.float32).reshape(3, 2)
        idx = np.zeros((3, 1), dtype=np.int64)
        w = np.ones((3, 1), dtype=np.float32)
        out = D.dispatch_reference(x, idx, w, np.array([2.0], dtype=np.float32))
        self.assertTrue(np.allclose(out, 2.0 * x))

    def test_dropped_pair_contributes_nothing(self):
        x = np.ones((2, 1), dtype=np.float32)
        idx = np.array([[0], [0]])
        w = np.ones((2, 1), dtype=np.float32)
        out = D.dispatch_reference(x, idx, w, np.array([1.0], dtype=np.float32), capacity=1)
        self.assertEqual(out.tolist(), [[1.0], [0.0]])


class GpuDispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gpu = D.MoeDispatchGpu()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _full(self, t, dim, e_count, k, seed, capacity=None):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((t, dim)).astype(np.float32)
        idx = np.argsort(rng.standard_normal((t, e_count)), axis=1)[:, :k]
        w = rng.uniform(0.1, 1.0, size=(t, k)).astype(np.float32)
        w = w / w.sum(axis=1, keepdims=True)
        scale = np.arange(1, e_count + 1, dtype=np.float32) * 0.5
        tok, slot_of, counts = D.build_plan(idx, e_count, capacity)
        gathered = self.gpu.gather(x, tok)
        expert_out = gathered * scale[np.repeat(np.arange(e_count), counts)][:, None] if len(tok) else gathered
        out = self.gpu.combine(expert_out, slot_of, w, t, k) if len(tok) else np.zeros_like(x)
        ref = D.dispatch_reference(x, idx, w, scale, capacity)
        return out, ref, gathered, x, tok

    def test_gather_copies_selected_rows(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((5, 8)).astype(np.float32)
        tok = np.array([4, 0, 0, 2], dtype=np.uint32)
        got = self.gpu.gather(x, tok)
        self.assertTrue(np.array_equal(got, x[tok.astype(int)]))

    def test_full_dispatch_matches_reference(self):
        out, ref, *_ = self._full(16, 32, 4, 2, seed=0)
        self.assertTrue(np.allclose(out, ref, rtol=1e-4, atol=1e-4))

    def test_more_experts_and_wider_dim(self):
        out, ref, *_ = self._full(24, 64, 8, 3, seed=1)
        self.assertTrue(np.allclose(out, ref, rtol=1e-4, atol=1e-4))

    def test_capacity_drop_matches_reference(self):
        out, ref, *_ = self._full(12, 16, 2, 2, seed=2, capacity=6)
        self.assertTrue(np.allclose(out, ref, rtol=1e-4, atol=1e-4))

    def test_empty_gather(self):
        x = np.zeros((3, 4), dtype=np.float32)
        self.assertEqual(self.gpu.gather(x, np.zeros(0, dtype=np.uint32)).shape, (0, 4))

    def test_combine_rejects_empty_expert_output(self):
        with self.assertRaises(ValueError):
            self.gpu.combine(np.zeros((0, 4), np.float32), np.zeros(2, np.uint32),
                             np.ones(2, np.float32), 1, 2)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (PlanTests, ReferenceTests, GpuDispatchTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("MOE_EXPERT_DISPATCH_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
