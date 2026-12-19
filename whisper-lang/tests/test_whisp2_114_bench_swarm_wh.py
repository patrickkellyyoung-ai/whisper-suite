"""Tests for whisper_lang/swarm_sdk/bench_swarm_wh.py (WHISP2-114-R2).

Checks the closed form against brute force, input validation, the generated `.wh`
source, real `.wh` runs through the CLI agreeing with Python at several sizes, the
benchmark's refusal to report timings when an answer is wrong (forced with a stub),
and the row shape of a real benchmark.

Run:  python -I tests\\test_whisp2_114_bench_swarm_wh.py   (prints WHISP2-114-R2 PASS)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "whisper_lang" / "swarm_sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

import bench_swarm_wh as bench  # noqa: E402


class ClosedFormTests(unittest.TestCase):
    def test_closed_form_matches_brute_force(self):
        for n in range(0, 300):
            self.assertEqual(bench.closed_form(n), sum(i * i for i in range(n)), n)

    def test_known_values(self):
        self.assertEqual(bench.closed_form(0), 0)
        self.assertEqual(bench.closed_form(1), 0)
        self.assertEqual(bench.closed_form(10), 285)
        self.assertEqual(bench.closed_form(100), 328350)

    def test_python_loop_matches_closed_form(self):
        for n in (0, 1, 7, 64, 500):
            self.assertEqual(bench.python_sum(n), bench.closed_form(n))


class ValidationTests(unittest.TestCase):
    def test_rejects_negative_too_large_and_non_integers(self):
        for bad in (-1, bench.MAX_N + 1):
            with self.assertRaises(bench.BenchError, msg=bad):
                bench.validate_n(bad)
        for bad in (1.5, "10", None, True):
            with self.assertRaises(bench.BenchError, msg=repr(bad)):
                bench.validate_n(bad)

    def test_accepts_the_boundaries(self):
        self.assertEqual(bench.validate_n(0), 0)
        self.assertEqual(bench.validate_n(bench.MAX_N), bench.MAX_N)

    def test_wh_program_rejects_invalid_n_before_writing_anything(self):
        with self.assertRaises(bench.BenchError):
            bench.wh_program(-5)


class SourceTests(unittest.TestCase):
    def test_generated_program_embeds_the_bound(self):
        source = bench.wh_program(42)
        self.assertIn("while i < 42:", source)
        self.assertIn("print(total)", source)
        self.assertTrue(source.startswith("fn main() -> i32:"))


class WhRunTests(unittest.TestCase):
    def test_real_wh_runs_agree_with_closed_form(self):
        for n in (0, 1, 10, 100):
            value, seconds = bench.run_wh(n)
            self.assertEqual(value, bench.closed_form(n), n)
            self.assertGreaterEqual(seconds, 0.0)

    def test_failed_wh_run_is_reported_not_swallowed(self):
        bad = bench.wh_program(3).replace("print(total)", "assert 1 == 2")
        with mock.patch.object(bench, "wh_program", return_value=bad):
            with self.assertRaises(bench.BenchError):
                bench.run_wh(3)


class BenchTests(unittest.TestCase):
    def test_real_benchmark_rows_have_the_expected_shape(self):
        rows = bench.bench(sizes=(50, 200))
        self.assertEqual([row["n"] for row in rows], [50, 200])
        for row in rows:
            self.assertTrue(row["match"])
            self.assertEqual(row["wh"], row["expected"])
            self.assertEqual(row["python"], row["expected"])
            self.assertIn("wh_seconds", row)
            self.assertIn("python_seconds", row)

    def test_wrong_wh_answer_blocks_timings(self):
        with mock.patch.object(bench, "run_wh", return_value=(999, 0.1)):
            with self.assertRaises(bench.BenchError) as caught:
                bench.bench(sizes=(10,))
        self.assertIn("answers disagree at n=10", str(caught.exception))

    def test_wrong_python_answer_blocks_timings(self):
        with mock.patch.object(bench, "run_python", return_value=(1, 0.0)):
            with self.assertRaises(bench.BenchError):
                bench.bench(sizes=(10,))


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("WHISP2-114-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
