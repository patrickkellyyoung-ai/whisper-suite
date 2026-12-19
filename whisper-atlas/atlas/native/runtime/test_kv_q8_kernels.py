"""Tests for the Q8_0 KV-cache quantize-on-write and dequant-on-read kernels."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kv_q8_kernels as K  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def test_block_scale_is_amax_over_127_rounded_to_f16(self):
        x = np.zeros(32, dtype=np.float32)
        x[3] = -12.7
        _, s = K.quantize_reference(x)
        self.assertEqual(float(s[0]), float(np.float16(12.7 / 127.0)))

    def test_extreme_value_maps_to_127(self):
        x = np.zeros(32, dtype=np.float32)
        x[0] = 5.0
        q, _ = K.quantize_reference(x)
        self.assertEqual(int(q[0]), 127)

    def test_all_zero_block_is_zero(self):
        q, s = K.quantize_reference(np.zeros(32, dtype=np.float32))
        self.assertTrue(np.all(q == 0) and np.all(s == 0))

    def test_quant_error_within_half_step_plus_scale_rounding(self):
        rng = np.random.default_rng(1)
        x = rng.standard_normal(256).astype(np.float32) * 4.0
        q, s = K.quantize_reference(x)
        deq = K.dequantize_reference(q, s)
        d = np.repeat(s, 32)
        self.assertTrue(np.all(np.abs(x - deq) <= 0.6 * np.maximum(d, 1e-12) + 1e-7))



class GpuKvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kern = K.KvQ8()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_quants_match_reference_exactly(self):
        rng = np.random.default_rng(2)
        x = (rng.standard_normal(16 * 128) * 2.0).astype(np.float32)
        q, _ = self.kern.quantize(x)
        q_ref, _ = K.quantize_reference(x)
        self.assertTrue(np.array_equal(q, q_ref))

    def test_scales_match_reference_exactly(self):
        rng = np.random.default_rng(3)
        x = (rng.standard_normal(64) * 9.0).astype(np.float32)
        _, s = self.kern.quantize(x)
        _, s_ref = K.quantize_reference(x)
        self.assertTrue(np.array_equal(s, s_ref))

    def test_roundtrip_error_bound_on_gpu(self):
        rng = np.random.default_rng(4)
        x = (rng.standard_normal(512) * 3.0).astype(np.float32)
        q, s = self.kern.quantize(x)
        deq = self.kern.dequantize(q, s)
        d = np.repeat(s, 32)
        self.assertTrue(np.all(np.abs(x - deq) <= 0.6 * np.maximum(d, 1e-12) + 1e-6))

    def test_dequant_matches_reference(self):
        rng = np.random.default_rng(5)
        x = (rng.standard_normal(128) * 5.0).astype(np.float32)
        q, s = self.kern.quantize(x)
        self.assertTrue(np.allclose(self.kern.dequantize(q, s), K.dequantize_reference(q, s), atol=1e-6))

    def test_zero_block_roundtrips_to_zero(self):
        x = np.zeros(64, dtype=np.float32)
        q, s = self.kern.quantize(x)
        self.assertTrue(np.all(self.kern.dequantize(q, s) == 0.0))

    def test_large_magnitudes_saturate_cleanly(self):
        x = np.array([1e4, -1e4] + [0.0] * 30, dtype=np.float32)
        q, s = self.kern.quantize(x)
        deq = self.kern.dequantize(q, s)
        self.assertTrue(np.all(np.isfinite(deq)))
        self.assertLessEqual(float(np.abs(q).max()), 127)

    def test_scale_count_validation(self):
        with self.assertRaises(ValueError):
            self.kern.dequantize(np.zeros(64, np.int32), np.zeros(1, np.float32))

    def test_quantize_length_validation(self):
        with self.assertRaises(ValueError):
            self.kern.quantize(np.zeros(33, dtype=np.float32))


def main() -> int:
    suite = unittest.TestSuite()
    for case in (ReferenceTests, GpuKvTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("KV_Q8_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
