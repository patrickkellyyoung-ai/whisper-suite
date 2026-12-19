"""Tests for Gemma-style soft-capping: CPU reference properties and the WGSL kernel."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import logit_softcap as S  # noqa: E402


class ReferenceTests(unittest.TestCase):
    def test_zero_maps_to_zero(self):
        self.assertEqual(float(S.softcap_reference(np.array([0.0]), 30.0)[0]), 0.0)

    def test_small_values_nearly_identity(self):
        x = np.array([0.5, -0.5], dtype=np.float32)
        self.assertTrue(np.allclose(S.softcap_reference(x, 30.0), x, rtol=1e-3))

    def test_bounded_by_cap(self):
        x = np.array([1e4, -1e4, 50.0, -50.0], dtype=np.float32)
        y = S.softcap_reference(x, 30.0)
        self.assertTrue(np.all(np.abs(y) <= 30.0 + 1e-5))

    def test_monotone_increasing(self):
        x = np.linspace(-100, 100, 401, dtype=np.float32)
        y = S.softcap_reference(x, 20.0)
        self.assertTrue(np.all(np.diff(y) >= 0))

    def test_odd_function(self):
        x = np.linspace(0.1, 90, 50, dtype=np.float32)
        self.assertTrue(np.allclose(S.softcap_reference(-x, 30.0), -S.softcap_reference(x, 30.0), atol=1e-6))

    def test_known_value(self):
        # cap * tanh(x/cap) at x = cap is cap * tanh(1)
        y = S.softcap_reference(np.array([30.0], dtype=np.float32), 30.0)
        self.assertAlmostEqual(float(y[0]), 30.0 * np.tanh(1.0), places=4)

    def test_nonpositive_cap_rejected(self):
        with self.assertRaises(ValueError):
            S.softcap_reference(np.array([1.0]), 0.0)


class GpuSoftCapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = S.SoftCap()
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_matches_reference_across_cap_boundary(self):
        x = np.linspace(-200, 200, 1001, dtype=np.float32).reshape(7, 143)
        got = self.kernel.apply(x, 30.0)
        ref = S.softcap_reference(x, 30.0)
        self.assertEqual(got.shape, x.shape)
        self.assertTrue(np.allclose(got, ref, rtol=1e-4, atol=1e-4))

    def test_large_magnitudes_do_not_overflow(self):
        x = np.array([1e6, -1e6, 3.4e38, -3.4e38], dtype=np.float32)
        got = self.kernel.apply(x, 50.0)
        self.assertTrue(np.all(np.isfinite(got)))
        self.assertTrue(np.allclose(got, [50.0, -50.0, 50.0, -50.0], atol=1e-4))

    def test_sign_preserved_near_zero(self):
        x = np.array([-1e-3, 1e-3], dtype=np.float32)
        got = self.kernel.apply(x, 30.0)
        self.assertLess(got[0], 0.0)
        self.assertGreater(got[1], 0.0)

    def test_cap_changes_result(self):
        x = np.array([10.0], dtype=np.float32)
        a = self.kernel.apply(x, 5.0)
        b = self.kernel.apply(x, 50.0)
        self.assertLess(float(a[0]), float(b[0]))

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            self.kernel.apply(np.zeros((0,), dtype=np.float32), 30.0)

    def test_nonpositive_cap_rejected_on_gpu(self):
        with self.assertRaises(ValueError):
            self.kernel.apply(np.ones(4, dtype=np.float32), -1.0)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (ReferenceTests, GpuSoftCapTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("LOGIT_SOFTCAP_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
