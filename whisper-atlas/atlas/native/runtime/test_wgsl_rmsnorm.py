"""GPU tests for atlas/native/runtime/wgsl_rmsnorm.py (ATLAS3-041-R2).

Each case runs the fused residual-add + RMSNorm shader on the WebGPU adapter and
compares both outputs with a float64 numpy reference. Dimensions cover one thread,
widths that are not a multiple of the 256-thread workgroup, and a wide row that
needs several strided passes per thread.

Run:  python -I atlas\\native\\runtime\\test_wgsl_rmsnorm.py   (prints ATLAS3-041-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgsl_rmsnorm as rn  # noqa: E402


def data(rows, dim, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((rows, dim)) * scale).astype(np.float32)
    r = (rng.standard_normal((rows, dim)) * scale).astype(np.float32)
    g = (rng.standard_normal(dim) + 1.0).astype(np.float32)
    return x, r, g


class GpuRmsNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = rn.RMSNormKernel()
        except rn.RMSNormError as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, rows, dim, seed, eps=1e-6, scale=1.0):
        x, r, g = data(rows, dim, seed, scale)
        y, s = self.kernel(x, r, g, eps=eps)
        want_y, want_s = rn.reference(x, r, g, eps)
        np.testing.assert_allclose(s.astype(np.float64), want_s, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(y.astype(np.float64), want_y, rtol=1e-4, atol=1e-5)

    def test_single_element_row(self):
        self._check(1, 1, seed=1)

    def test_width_not_multiple_of_workgroup(self):
        self._check(3, 257, seed=2)

    def test_typical_model_width_multi_pass(self):
        self._check(8, 4096, seed=3)

    def test_residual_zero_is_plain_rmsnorm(self):
        x, _, g = data(4, 300, seed=4)
        y, s = self.kernel(x, np.zeros_like(x), g, eps=1e-6)
        np.testing.assert_allclose(s, x, rtol=0, atol=0)
        want, _ = rn.reference(x, np.zeros_like(x), g, 1e-6)
        np.testing.assert_allclose(y.astype(np.float64), want, rtol=1e-4, atol=1e-5)

    def test_output_has_unit_rms_before_gamma(self):
        x, r, _ = data(5, 512, seed=5)
        g = np.ones(512, dtype=np.float32)
        y, _ = self.kernel(x, r, g, eps=1e-12)
        rms = np.sqrt(np.mean(y.astype(np.float64) ** 2, axis=1))
        np.testing.assert_allclose(rms, 1.0, rtol=1e-4)

    def test_gamma_scales_output_linearly(self):
        x, r, g = data(2, 128, seed=6)
        y1, _ = self.kernel(x, r, g, eps=1e-6)
        y2, _ = self.kernel(x, r, 3.0 * g, eps=1e-6)
        np.testing.assert_allclose(y2, 3.0 * y1, rtol=1e-5, atol=1e-6)

    def test_large_magnitudes_stay_finite_and_match(self):
        self._check(2, 256, seed=7, scale=1e3)

    def test_zero_row_gives_zero_output_with_eps(self):
        x = np.zeros((2, 64), dtype=np.float32)
        y, s = self.kernel(x, x.copy(), np.ones(64, dtype=np.float32), eps=1e-5)
        np.testing.assert_array_equal(y, np.zeros((2, 64), dtype=np.float32))
        np.testing.assert_array_equal(s, np.zeros((2, 64), dtype=np.float32))

    def test_repeat_calls_are_deterministic(self):
        x, r, g = data(6, 999, seed=8)
        a = self.kernel(x, r, g, eps=1e-6)
        b = self.kernel(x, r, g, eps=1e-6)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


class RmsNormValidationTests(unittest.TestCase):
    def test_x_must_be_two_dimensional(self):
        with self.assertRaises(rn.RMSNormError):
            rn.validate(np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.float32),
                        np.zeros(4, dtype=np.float32), 1e-6)

    def test_shapes_must_agree(self):
        x = np.zeros((2, 8), dtype=np.float32)
        with self.assertRaises(rn.RMSNormError):
            rn.validate(x, np.zeros((2, 7), dtype=np.float32), np.zeros(8, dtype=np.float32), 1e-6)
        with self.assertRaises(rn.RMSNormError):
            rn.validate(x, x.copy(), np.zeros(7, dtype=np.float32), 1e-6)

    def test_dtype_must_be_float32(self):
        x = np.zeros((1, 8), dtype=np.float64)
        with self.assertRaises(rn.RMSNormError):
            rn.validate(x, x.copy(), np.zeros(8, dtype=np.float32), 1e-6)

    def test_non_finite_values_rejected(self):
        x = np.zeros((1, 8), dtype=np.float32)
        x[0, 2] = np.inf
        with self.assertRaises(rn.RMSNormError):
            rn.validate(x, np.zeros_like(x), np.ones(8, dtype=np.float32), 1e-6)

    def test_eps_must_be_positive(self):
        x = np.zeros((1, 8), dtype=np.float32)
        for bad in (0.0, -1e-6, True, "1e-6"):
            with self.assertRaises(rn.RMSNormError, msg=repr(bad)):
                rn.validate(x, x.copy(), np.ones(8, dtype=np.float32), bad)

    def test_width_limits(self):
        with self.assertRaises(rn.RMSNormError):
            rn.validate(np.zeros((1, 0), dtype=np.float32), np.zeros((1, 0), dtype=np.float32),
                        np.zeros(0, dtype=np.float32), 1e-6)
        big = np.zeros((1, rn.MAX_D + 1), dtype=np.float32)
        with self.assertRaises(rn.RMSNormError):
            rn.validate(big, big.copy(), np.ones(rn.MAX_D + 1, dtype=np.float32), 1e-6)

    def test_reference_matches_definition(self):
        x = np.array([[3.0, 4.0]], dtype=np.float32)
        y, s = rn.reference(x, np.zeros_like(x), np.ones(2, dtype=np.float32), 0.0 + 1e-12)
        np.testing.assert_allclose(y, x / np.sqrt(12.5), rtol=1e-9)
        np.testing.assert_allclose(s, x)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-041-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
