"""Tests for whisper_lang/v2_ai/ex_simd_ecs.py (WHISP2-026-R2).

Checks the SIMD ECS tick against the scalar reference across entity counts that
exercise the 4-lane body and every scalar-tail length, multi-step drift, field
clamping at all four edges, the verifier's ability to reject a broken tick, and
input validation.

Run:  python -I whisper_lang\\tests\\test_whisp2_026_ex_simd_ecs.py   (prints WHISP2-026-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_ai import ex_simd_ecs as ecs  # noqa: E402


def make_world(px, py, vx, vy, width=100.0, height=100.0):
    return ecs.World(list(map(float, px)), list(map(float, py)),
                     list(map(float, vx)), list(map(float, vy)), width, height)


class TickMatchesReferenceTests(unittest.TestCase):
    def test_every_tail_length_matches(self):
        # 0..3 leftover entities after the 4-lane body, across several body sizes.
        for n in range(0, 13):
            world = ecs.random_world(n, seed=n)
            worst = ecs.verify(world, 1 / 60, steps=3)
            self.assertLessEqual(worst, 1e-9, msg=f"n={n}")

    def test_large_population_matches_over_many_ticks(self):
        world = ecs.random_world(1001, seed=7)
        self.assertLessEqual(ecs.verify(world, 1 / 60, steps=25), 1e-9)

    def test_single_tick_arithmetic_is_exact(self):
        w = make_world([10, 20, 30, 40, 50], [10, 20, 30, 40, 50],
                       [1, -2, 3, -4, 5], [0.5, 0.5, 0.5, 0.5, 0.5])
        ecs.step_simd(w, 2.0)
        self.assertEqual(w.px, [12.0, 16.0, 36.0, 32.0, 60.0])
        self.assertEqual(w.py, [11.0, 21.0, 31.0, 41.0, 51.0])

    def test_simd_and_scalar_agree_on_the_same_input(self):
        a = ecs.random_world(37, seed=3)
        b = a.copy()
        ecs.step_scalar(a, 0.1)
        ecs.step_simd(b, 0.1)
        for u, v in zip(a.px + a.py, b.px + b.py):
            self.assertAlmostEqual(u, v, places=9)


class FieldClampingTests(unittest.TestCase):
    def test_all_four_edges_clamp(self):
        w = make_world([1.0, 99.0, 50.0, 50.0], [50.0, 50.0, 1.0, 99.0],
                       [-100.0, 100.0, 0.0, 0.0], [0.0, 0.0, -100.0, 100.0])
        ecs.step_simd(w, 1.0)
        self.assertEqual(w.px[0], 0.0)     # left edge
        self.assertEqual(w.px[1], 100.0)   # right edge
        self.assertEqual(w.py[2], 0.0)     # top edge
        self.assertEqual(w.py[3], 100.0)   # bottom edge

    def test_clamped_positions_stay_inside_the_field(self):
        w = ecs.random_world(200, seed=9, width=10.0, height=5.0)
        for _ in range(40):
            ecs.step_simd(w, 0.5)
        self.assertTrue(all(0.0 <= x <= 10.0 for x in w.px))
        self.assertTrue(all(0.0 <= y <= 5.0 for y in w.py))

    def test_zero_velocity_holds_position(self):
        w = make_world([5.0] * 6, [7.0] * 6, [0.0] * 6, [0.0] * 6)
        ecs.step_simd(w, 0.25)
        self.assertEqual(w.px, [5.0] * 6)
        self.assertEqual(w.py, [7.0] * 6)


class VerifierCanFailTests(unittest.TestCase):
    def test_broken_simd_tick_is_detected(self):
        original = ecs.step_simd

        def broken(world, dt):
            original(world, dt)
            if world.px:
                world.px[-1] += 0.5

        world = ecs.random_world(9, seed=2)
        ecs.step_simd = broken
        try:
            with self.assertRaises(ecs.EcsError):
                ecs.verify(world, 1 / 60)
        finally:
            ecs.step_simd = original

    def test_verify_reports_zero_difference_on_a_correct_tick(self):
        self.assertEqual(ecs.verify(ecs.random_world(8, seed=4), 0.02, steps=2), 0.0)


class ValidationTests(unittest.TestCase):
    def test_component_lengths_must_agree(self):
        with self.assertRaises(ecs.EcsError):
            ecs.World([1.0], [1.0, 2.0], [0.0], [0.0])

    def test_field_must_be_positive(self):
        with self.assertRaises(ecs.EcsError):
            ecs.World([], [], [], [], width=0.0)

    def test_components_must_be_floats(self):
        with self.assertRaises(ecs.EcsError):
            ecs.World([1], [1], [0.0], [0.0])

    def test_dt_must_be_positive_number(self):
        w = ecs.random_world(4, seed=1)
        for bad in (0, -0.1, True, "0.1"):
            with self.assertRaises(ecs.EcsError, msg=repr(bad)):
                ecs.step_simd(w, bad)
            with self.assertRaises(ecs.EcsError, msg=repr(bad)):
                ecs.step_scalar(w, bad)

    def test_negative_entity_count_rejected(self):
        with self.assertRaises(ecs.EcsError):
            ecs.random_world(-1)

    def test_steps_must_be_positive_integer(self):
        w = ecs.random_world(4, seed=1)
        for bad in (0, -3, True, 1.5):
            with self.assertRaises(ecs.EcsError, msg=repr(bad)):
                ecs.verify(w, 0.1, steps=bad)

    def test_empty_world_ticks_without_error(self):
        w = ecs.random_world(0)
        ecs.step_simd(w, 0.1)
        self.assertEqual(len(w), 0)


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_reports_both_paths(self):
        res = ecs.benchmark(n=64, steps=2)
        self.assertGreater(res["scalar"], 0.0)
        self.assertGreater(res["simd"], 0.0)
        self.assertEqual(res["entities"], 64)
        self.assertEqual(res["steps"], 2)

    def test_main_prints_pass_token(self):
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = ecs.main(["--entities", "50", "--steps", "3"])
        self.assertEqual(code, 0)
        self.assertIn(ecs.PASS_TOKEN, buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-026-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
