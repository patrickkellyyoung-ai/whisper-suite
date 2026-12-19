"""Tests for the per-head Q/K RMSNorm kernel against the CPU reference."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import qk_norm as Q  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def test_unit_rms_with_unit_weight(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)  # rms = sqrt(12.5)
        y = Q.qk_norm_reference(x, np.ones(2, dtype=np.float32), eps=0.0)
        self.assertAlmostEqual(float(np.mean(y ** 2)), 1.0, places=5)

    def test_each_row_normalised_independently(self):
        x = np.array([[1.0, 1.0], [100.0, 100.0]], dtype=np.float32)
        y = Q.qk_norm_reference(x, np.ones(2, dtype=np.float32), eps=0.0)
        self.assertTrue(np.allclose(y[0], y[1], atol=1e-5))

    def test_scale_invariance(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((3, 16)).astype(np.float32)
        w = np.ones(16, dtype=np.float32)
        a = Q.qk_norm_reference(x, w, eps=0.0)
        b = Q.qk_norm_reference(x * 7.5, w, eps=0.0)
        self.assertTrue(np.allclose(a, b, atol=1e-5))

    def test_weight_applied_per_dimension(self):
        x = np.array([[1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
        w = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        y = Q.qk_norm_reference(x, w, eps=0.0)
        self.assertTrue(np.allclose(y[0], w, atol=1e-6))

    def test_weight_length_checked(self):
        with self.assertRaises(ValueError):
            Q.qk_norm_reference(np.zeros((2, 4), np.float32), np.ones(3, np.float32))


class GpuQkNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = Q.QkNorm()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_qwen3_sized_heads_match_reference(self):
        rng = np.random.default_rng(0)
        x = rng.standard_normal((8, 4, 128)).astype(np.float32) * 3.0
        w = rng.uniform(0.5, 1.5, size=128).astype(np.float32)
        got = self.kernel.apply(x, w)
        ref = Q.qk_norm_reference(x, w)
        self.assertEqual(got.shape, x.shape)
        self.assertTrue(np.allclose(got, ref, rtol=1e-4, atol=1e-4))

    def test_head_dim_not_multiple_of_workgroup(self):
        rng = np.random.default_rng(3)
        x = rng.standard_normal((5, 96)).astype(np.float32)
        w = rng.uniform(0.5, 2.0, size=96).astype(np.float32)
        self.assertTrue(np.allclose(self.kernel.apply(x, w), Q.qk_norm_reference(x, w), atol=1e-4))

    def test_head_dim_larger_than_threads(self):
        rng = np.random.default_rng(4)
        x = rng.standard_normal((2, 256)).astype(np.float32)
        w = np.ones(256, dtype=np.float32)
        self.assertTrue(np.allclose(self.kernel.apply(x, w), Q.qk_norm_reference(x, w), atol=1e-4))

    def test_zero_row_stays_zero(self):
        x = np.zeros((1, 64), dtype=np.float32)
        y = self.kernel.apply(x, np.ones(64, dtype=np.float32))
        self.assertTrue(np.all(y == 0.0))

    def test_rows_are_not_mixed_across_heads(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((3, 64)).astype(np.float32)
        w = np.ones(64, dtype=np.float32)
        full = self.kernel.apply(x, w)
        single = self.kernel.apply(x[1:2], w)
        self.assertTrue(np.allclose(full[1:2], single, atol=1e-6))

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.kernel.apply(np.zeros((2, 4), np.float32), np.ones(3, np.float32))
        with self.assertRaises(ValueError):
            self.kernel.apply(np.zeros((2, 4), np.float32), np.ones(4, np.float32), eps=0.0)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (ReferenceTests, GpuQkNormTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("QK_NORM_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
