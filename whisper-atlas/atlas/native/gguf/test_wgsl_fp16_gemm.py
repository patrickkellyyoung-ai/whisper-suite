"""Tests for the tiled WGSL F16 x F16 prefill GEMM against a CPU reference."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import wgsl_fp16_gemm as G  # noqa: E402


class PackingTests(unittest.TestCase):
    def test_pack_even_count_length(self):
        self.assertEqual(len(G.pack_f16(np.zeros((2, 3), dtype=np.float16))), 12)

    def test_pack_odd_count_is_padded_to_word(self):
        self.assertEqual(len(G.pack_f16(np.zeros(5, dtype=np.float16))), 12)

    def test_reference_matches_numpy(self):
        rng = np.random.default_rng(4)
        a = rng.standard_normal((3, 4)).astype(np.float16)
        b = rng.standard_normal((4, 2)).astype(np.float16)
        self.assertTrue(np.allclose(G.gemm_reference(a, b), a.astype(np.float32) @ b.astype(np.float32)))


class GpuGemmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gemm = G.F16Gemm()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, m, k, n, seed):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((m, k)).astype(np.float16)
        b = rng.standard_normal((k, n)).astype(np.float16)
        got = self.gemm.matmul(a, b)
        ref = G.gemm_reference(a, b)
        self.assertEqual(got.shape, (m, n))
        self.assertTrue(np.allclose(got, ref, rtol=1e-3, atol=2e-3), np.abs(got - ref).max())

    def test_tile_aligned_square(self):
        self._check(32, 32, 32, 1)

    def test_non_aligned_edges(self):
        self._check(37, 50, 23, 2)

    def test_k_larger_than_tile_multiple_tiles(self):
        self._check(20, 100, 17, 3)

    def test_single_row_and_column(self):
        self._check(1, 16, 1, 4)

    def test_identity_returns_a(self):
        rng = np.random.default_rng(9)
        a = rng.standard_normal((18, 18)).astype(np.float16)
        eye = np.eye(18, dtype=np.float16)
        self.assertTrue(np.allclose(self.gemm.matmul(a, eye), a.astype(np.float32), atol=1e-3))

    def test_zero_matrix_gives_zero(self):
        a = np.zeros((5, 7), dtype=np.float16)
        b = np.ones((7, 4), dtype=np.float16)
        self.assertTrue(np.all(self.gemm.matmul(a, b) == 0.0))

    def test_dimension_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            self.gemm.matmul(np.zeros((2, 3), np.float16), np.zeros((4, 2), np.float16))

    def test_empty_rejected(self):
        with self.assertRaises(ValueError):
            self.gemm.matmul(np.zeros((0, 3), np.float16), np.zeros((3, 2), np.float16))

    def test_non_2d_rejected(self):
        with self.assertRaises(ValueError):
            self.gemm.matmul(np.zeros(3, np.float16), np.zeros((3, 2), np.float16))


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("WGSL_FP16_GEMM_TESTS: PASS")
    sys.exit(0 if ok else 1)
