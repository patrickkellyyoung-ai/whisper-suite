"""Tests for the quantized MatVec micro-benchmark harness."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant_bench as B  # noqa: E402


class FakeClock:
    """Deterministic clock: each call to fn() advances time by the next step."""

    def __init__(self, steps):
        self._steps = list(steps)
        self._t = 0.0
        self._calls = 0

    def __call__(self):
        # Two reads per timed sample: start, then end (end - start = step).
        if self._calls % 2 == 0:
            self._start = self._t
        else:
            self._t = self._start + self._steps.pop(0)
        self._calls += 1
        return self._t


class TimingTests(unittest.TestCase):
    def test_median_min_max_from_injected_clock(self):
        clock = FakeClock([0.3, 0.1, 0.2])
        stats = B.time_callable(lambda: None, warmup=0, repeats=3, clock=clock)
        self.assertAlmostEqual(stats.median_s, 0.2)
        self.assertAlmostEqual(stats.min_s, 0.1)
        self.assertAlmostEqual(stats.max_s, 0.3)
        self.assertEqual(stats.repeats, 3)

    def test_warmup_calls_are_not_timed(self):
        calls = []
        clock = FakeClock([0.5])
        B.time_callable(lambda: calls.append(1), warmup=3, repeats=1, clock=clock)
        self.assertEqual(len(calls), 4)  # 3 warm-up + 1 timed

    def test_zero_repeats_rejected(self):
        with self.assertRaises(ValueError):
            B.time_callable(lambda: None, repeats=0)

    def test_negative_warmup_rejected(self):
        with self.assertRaises(ValueError):
            B.time_callable(lambda: None, warmup=-1)

    def test_backwards_clock_rejected(self):
        ticks = iter([5.0, 4.0])
        with self.assertRaises(ValueError):
            B.time_callable(lambda: None, warmup=0, repeats=1, clock=lambda: next(ticks))


class MathTests(unittest.TestCase):
    def test_gbps_definition(self):
        self.assertAlmostEqual(B.achieved_gbps(2 * B.GB, 1.0), 2.0)
        self.assertAlmostEqual(B.achieved_gbps(B.GB, 0.5), 2.0)

    def test_gbps_rejects_zero_time(self):
        with self.assertRaises(ValueError):
            B.achieved_gbps(10, 0.0)

    def test_gbps_rejects_negative_bytes(self):
        with self.assertRaises(ValueError):
            B.achieved_gbps(-1, 1.0)

    def test_tok_s_bandwidth_bound(self):
        # 4 GB of weights per token at 100 GB/s -> 25 tok/s at full efficiency
        self.assertEqual(B.estimate_tok_s(4 * B.GB, 100.0), 25.0)

    def test_tok_s_scales_with_efficiency(self):
        self.assertAlmostEqual(B.estimate_tok_s(4 * B.GB, 100.0, efficiency=0.5), 12.5)

    def test_tok_s_validation(self):
        with self.assertRaises(ValueError):
            B.estimate_tok_s(0, 100.0)
        with self.assertRaises(ValueError):
            B.estimate_tok_s(1, 0.0)
        with self.assertRaises(ValueError):
            B.estimate_tok_s(1, 1.0, efficiency=0.0)
        with self.assertRaises(ValueError):
            B.estimate_tok_s(1, 1.0, efficiency=1.5)


class RunBenchTests(unittest.TestCase):
    def test_run_bench_combines_timing_and_bandwidth(self):
        clock = FakeClock([0.25])
        res = B.run_bench("fake", lambda: None, bytes_moved=B.GB, warmup=0, repeats=1, clock=clock)
        self.assertEqual(res.label, "fake")
        self.assertAlmostEqual(res.gbps, 4.0)
        self.assertEqual(res.bytes_moved, B.GB)

    def test_report_lists_each_result(self):
        clock = FakeClock([0.5])
        res = B.run_bench("row", lambda: None, bytes_moved=B.GB, warmup=0, repeats=1, clock=clock)
        text = B.format_report([res])
        self.assertIn("row", text)
        self.assertIn("2.000", text)


class RealBenchmarkTests(unittest.TestCase):
    def test_q4k_cpu_matvec_reports_positive_throughput(self):
        res = B.bench_q4k_cpu_matvec(rows=16, blocks_per_row=2, repeats=2)
        self.assertEqual(res.label, "q4k_cpu_matvec")
        self.assertEqual(res.bytes_moved, 16 * 2 * 144)
        self.assertGreater(res.timing.median_s, 0.0)
        self.assertGreater(res.gbps, 0.0)


def main() -> int:
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite()
    for case in (TimingTests, MathTests, RunBenchTests, RealBenchmarkTests):
        suite.addTests(loader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("QUANT_BENCH_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
