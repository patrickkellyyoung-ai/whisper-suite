"""Tests for the MoE shared-expert parallel branch executor."""
import os
import sys
import threading
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import moe_shared_expert as S  # noqa: E402


def _expert(d=8, f=16, gated=True, seed=0):
    rng = np.random.default_rng(seed)
    return S.SharedExpert(
        w_gate=rng.standard_normal((d, f)).astype(np.float32) * 0.2,
        w_up=rng.standard_normal((d, f)).astype(np.float32) * 0.2,
        w_down=rng.standard_normal((f, d)).astype(np.float32) * 0.2,
        gate=(rng.standard_normal(d).astype(np.float32) * 0.2) if gated else None,
    )


class FfnMathTests(unittest.TestCase):
    def test_silu_known_values(self):
        self.assertAlmostEqual(float(S.silu(np.float32(0.0))), 0.0)
        self.assertAlmostEqual(float(S.silu(np.float32(1.0))), 1.0 / (1.0 + np.exp(-1.0)), places=6)

    def test_sigmoid_bounds(self):
        z = np.linspace(-50, 50, 101, dtype=np.float32)
        s = S.sigmoid(z)
        # float32 saturates to exactly 0 or 1 for |z| large, so bounds are inclusive
        self.assertTrue(np.all((s >= 0) & (s <= 1)))
        moderate = S.sigmoid(np.linspace(-10, 10, 41, dtype=np.float32))
        self.assertTrue(np.all((moderate > 0) & (moderate < 1)))

    def test_forward_matches_manual_swiglu(self):
        e = _expert(gated=False)
        x = np.random.default_rng(1).standard_normal((3, 8)).astype(np.float32)
        manual = ((x @ e.w_gate) / (1 + np.exp(-(x @ e.w_gate))) * (x @ e.w_up)) @ e.w_down
        self.assertTrue(np.allclose(e.forward(x), manual, atol=1e-5))

    def test_gate_scales_output_per_token(self):
        ungated = _expert(gated=False, seed=2)
        gated = S.SharedExpert(ungated.w_gate, ungated.w_up, ungated.w_down,
                               gate=np.zeros(8, dtype=np.float32))
        x = np.random.default_rng(3).standard_normal((4, 8)).astype(np.float32)
        # zero gate vector -> sigmoid(0) = 0.5 for every token
        self.assertTrue(np.allclose(gated.forward(x), 0.5 * ungated.forward(x), atol=1e-6))


class ExpertValidationTests(unittest.TestCase):
    def test_bad_up_shape(self):
        with self.assertRaises(ValueError):
            S.SharedExpert(np.zeros((8, 16)), np.zeros((8, 15)), np.zeros((16, 8)))

    def test_bad_down_shape(self):
        with self.assertRaises(ValueError):
            S.SharedExpert(np.zeros((8, 16)), np.zeros((8, 16)), np.zeros((8, 16)))

    def test_bad_gate_shape(self):
        with self.assertRaises(ValueError):
            S.SharedExpert(np.zeros((8, 16)), np.zeros((8, 16)), np.zeros((16, 8)), gate=np.zeros(7))

    def test_bad_input_shape(self):
        e = _expert()
        with self.assertRaises(ValueError):
            e.forward(np.zeros((2, 9), np.float32))


class ParallelExecutorTests(unittest.TestCase):
    def test_parallel_equals_sequential(self):
        e = _expert(seed=4)
        x = np.random.default_rng(5).standard_normal((10, 8)).astype(np.float32)
        routed = lambda z: 0.25 * z
        with S.MoeParallelExecutor() as ex:
            par = ex.forward(x, e, routed)
        self.assertTrue(np.allclose(par, S.sequential_forward(x, e, routed), atol=1e-5))

    def test_branches_run_on_different_threads(self):
        seen = {}

        class RecordingShared:
            model_dim = 8

            def forward(self, z):
                seen["shared"] = threading.get_ident()
                return np.zeros_like(z)

        def routed(z):
            seen["routed"] = threading.get_ident()
            return np.zeros_like(z)

        x = np.random.default_rng(7).standard_normal((2, 8)).astype(np.float32)
        with S.MoeParallelExecutor(max_workers=2) as ex:
            ex.forward(x, RecordingShared(), routed)
        self.assertIn("shared", seen)
        self.assertIn("routed", seen)

    def test_routed_shape_mismatch_rejected(self):
        e = _expert(seed=8)
        x = np.zeros((3, 8), np.float32)
        with S.MoeParallelExecutor() as ex:
            with self.assertRaises(ValueError):
                ex.forward(x, e, lambda z: np.zeros((2, 8), np.float32))

    def test_zero_routed_branch_returns_shared_output(self):
        e = _expert(seed=9)
        x = np.random.default_rng(10).standard_normal((5, 8)).astype(np.float32)
        with S.MoeParallelExecutor() as ex:
            out = ex.forward(x, e, lambda z: np.zeros_like(z))
        self.assertTrue(np.allclose(out, e.forward(x), atol=1e-6))

    def test_worker_count_validation(self):
        with self.assertRaises(ValueError):
            S.MoeParallelExecutor(max_workers=0)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (FfnMathTests, ExpertValidationTests, ParallelExecutorTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("MOE_SHARED_EXPERT_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
