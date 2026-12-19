"""GPU tests for atlas/native/runtime/wgsl_swiglu.py (ATLAS3-045-R2).

Checks the SwiGLU and GeGLU gating shader against a float64 reference on the
WebGPU adapter. Covers saturating inputs (where the clamps take over), exact
known values, the tanh-GELU against the exact erf-GELU, flat and 2-D shapes,
determinism, and input validation.

Run:  python -I atlas\\native\\runtime\\test_wgsl_swiglu.py   (prints ATLAS3-045-R2 PASS)
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgsl_swiglu as sg  # noqa: E402


class GpuSwiGluTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = sg.SwiGLUKernel()
        except sg.SwiGLUError as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _check(self, shape, mode, seed, scale=2.0):
        rng = np.random.default_rng(seed)
        g = (rng.standard_normal(shape) * scale).astype(np.float32)
        u = (rng.standard_normal(shape)).astype(np.float32)
        got = self.kernel(g, u, mode).astype(np.float64)
        want = sg.reference(g, u, mode)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-5)

    def test_swiglu_flat_non_multiple_of_workgroup(self):
        self._check((1000,), "swiglu", seed=1)

    def test_geglu_flat_non_multiple_of_workgroup(self):
        self._check((999,), "geglu", seed=2)

    def test_two_dimensional_activation_keeps_shape(self):
        g = np.random.default_rng(3).standard_normal((4, 1536)).astype(np.float32)
        u = np.ones_like(g)
        out = self.kernel(g, u, "swiglu")
        self.assertEqual(out.shape, (4, 1536))
        np.testing.assert_allclose(out.astype(np.float64), sg.reference(g, u, "swiglu"), rtol=1e-4, atol=1e-5)

    def test_known_values(self):
        g = np.array([0.0, 1.0], dtype=np.float32)
        u = np.array([5.0, 2.0], dtype=np.float32)
        out = self.kernel(g, u, "swiglu")
        # silu(0) = 0 so the first output is 0; silu(1) = 1 / (1 + e^-1)
        self.assertAlmostEqual(float(out[0]), 0.0, places=6)
        self.assertAlmostEqual(float(out[1]), 2.0 / (1.0 + math.exp(-1.0)), places=5)

    def test_saturated_negative_gate_gives_zero(self):
        g = np.full(64, -60.0, dtype=np.float32)
        out = self.kernel(g, np.full(64, 7.0, dtype=np.float32), "swiglu")
        np.testing.assert_allclose(out, 0.0, atol=1e-30)

    def test_large_positive_gate_is_identity_times_up(self):
        g = np.full(32, 30.0, dtype=np.float32)
        u = np.linspace(-1, 1, 32, dtype=np.float32)
        out = self.kernel(g, u, "swiglu")
        np.testing.assert_allclose(out, 30.0 / (1 + math.exp(-30.0)) * u, rtol=1e-4, atol=1e-5)

    def test_geglu_saturation_clamps(self):
        g = np.array([-50.0, 50.0], dtype=np.float32)
        u = np.array([3.0, 3.0], dtype=np.float32)
        out = self.kernel(g, u, "geglu")
        self.assertAlmostEqual(float(out[0]), 0.0, places=6)
        self.assertAlmostEqual(float(out[1]), 150.0, places=3)

    def test_tanh_gelu_is_close_to_exact_gelu(self):
        x = np.linspace(-4, 4, 201)
        exact = 0.5 * x * (1.0 + np.array([math.erf(v / math.sqrt(2.0)) for v in x]))
        approx = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x ** 3)))
        self.assertLess(float(np.max(np.abs(exact - approx))), 1e-3)

    def test_geglu_on_gpu_matches_reference(self):
        rng = np.random.default_rng(9)
        g = (rng.standard_normal(512) * 3).astype(np.float32)
        u = rng.standard_normal(512).astype(np.float32)
        got = self.kernel(g, u, "geglu").astype(np.float64)
        np.testing.assert_allclose(got, sg.reference(g, u, "geglu"), rtol=1e-4, atol=1e-5)

    def test_repeat_calls_are_deterministic(self):
        rng = np.random.default_rng(10)
        g = rng.standard_normal(777).astype(np.float32)
        u = rng.standard_normal(777).astype(np.float32)
        np.testing.assert_array_equal(self.kernel(g, u, "swiglu"), self.kernel(g, u, "swiglu"))


class SwiGLUValidationTests(unittest.TestCase):
    def test_unknown_mode_rejected(self):
        a = np.zeros(4, dtype=np.float32)
        with self.assertRaises(sg.SwiGLUError):
            sg.validate(a, a.copy(), "relu")

    def test_shapes_must_match(self):
        with self.assertRaises(sg.SwiGLUError):
            sg.validate(np.zeros(4, dtype=np.float32), np.zeros(5, dtype=np.float32), "swiglu")

    def test_empty_input_rejected(self):
        with self.assertRaises(sg.SwiGLUError):
            sg.validate(np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), "swiglu")

    def test_dtype_must_be_float32(self):
        a = np.zeros(4, dtype=np.float64)
        with self.assertRaises(sg.SwiGLUError):
            sg.validate(a, a.copy(), "swiglu")

    def test_non_finite_rejected(self):
        g = np.zeros(4, dtype=np.float32)
        g[1] = np.nan
        with self.assertRaises(sg.SwiGLUError):
            sg.validate(g, np.zeros(4, dtype=np.float32), "swiglu")

    def test_reference_matches_closed_form(self):
        g = np.array([2.0], dtype=np.float32)
        u = np.array([3.0], dtype=np.float32)
        self.assertAlmostEqual(float(sg.reference(g, u, "swiglu")[0]),
                               2.0 / (1 + math.exp(-2.0)) * 3.0, places=9)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-045-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
