"""Tests for the wh bench harness with outlier rejection (WHISP2-098)."""

import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk import wh_bench as wb  # noqa: E402

WH_GOOD = '''# token: BENCH_OK
fn add(a: Int, b: Int) -> Int:
    return a + b

fn main():
    let r = add(2, 3)
    assert(r == 5)
    print("BENCH_OK")
    return true
'''

WH_BAD = '''fn main():
    assert(false)
    return true
'''


class FakeClock:
    """Deterministic clock: each run consumes (start, start+duration)."""

    def __init__(self, warmup=0, durations=()):
        # benchmark only reads the clock around measured iterations (warmup
        # calls are untimed), so durations covers iterations only.
        self.durations = list(durations)
        self.calls = 0
        self.t = 0.0

    def __call__(self):
        if self.calls % 2 == 0:
            self.calls += 1
            return self.t
        i = self.calls // 2
        self.t += self.durations[i]
        self.calls += 1
        return self.t


class StatisticsTests(unittest.TestCase):
    def test_percentile_linear_interpolation_and_validation(self):
        data = [4, 1, 3, 2]
        self.assertEqual(wb.percentile(data, 0), 1.0)
        self.assertEqual(wb.percentile(data, 100), 4.0)
        self.assertEqual(wb.percentile(data, 50), 2.5)
        self.assertEqual(wb.percentile([10, 20, 30], 50), 20.0)
        self.assertAlmostEqual(wb.percentile([1, 2, 3, 4], 25), 1.75)
        self.assertAlmostEqual(wb.percentile([1, 2, 3, 4], 75), 3.25)
        self.assertEqual(wb.percentile([7], 37), 7.0)
        for bad in (-1, 101, float("nan")):
            with self.assertRaises(wb.BenchError):
                wb.percentile(data, bad)
        with self.assertRaises(wb.BenchError):
            wb.percentile([], 50)

    def test_iqr_rejects_upper_and_lower_outliers(self):
        data = [10, 11, 12, 11, 10, 12, 100, -50]
        res = wb.outlier_rejection(data, method="iqr")
        self.assertEqual(res.method, "iqr")
        self.assertEqual(res.k, 1.5)
        self.assertIn(100.0, res.rejected)
        self.assertIn(-50.0, res.rejected)
        self.assertEqual(res.n_kept, 6)
        self.assertEqual(res.n_rejected, 2)
        self.assertTrue(all(not (res.lower_fence <= x <= res.upper_fence)
                            for x in res.rejected))
        self.assertTrue(all(res.lower_fence <= x <= res.upper_fence
                            for x in res.kept))
        # Wider k keeps the 100 outlier.
        wide = wb.outlier_rejection(data, method="iqr", k=100.0)
        self.assertEqual(wide.n_rejected, 0)
        self.assertIn(100.0, wide.kept)

    def test_iqr_zero_spread_keeps_equal_values(self):
        res = wb.outlier_rejection([5, 5, 5, 5], method="iqr")
        self.assertEqual(res.n_kept, 4)
        res2 = wb.outlier_rejection([5, 5, 5, 9], method="iqr")
        self.assertEqual(res2.kept, [5.0, 5.0, 5.0])
        self.assertEqual(res2.rejected, [9.0])

    def test_mad_rejects_spike_and_handles_zero_mad(self):
        res = wb.outlier_rejection([10, 11, 12, 11, 10, 12, 100], method="mad")
        self.assertEqual(res.k, 3.5)
        self.assertEqual(res.rejected, [100.0])
        self.assertEqual(res.n_kept, 6)
        self.assertLess(res.lower_fence, 10)
        self.assertGreater(res.upper_fence, 12)
        zero = wb.outlier_rejection([5, 5, 5, 5], method="mad")
        self.assertEqual(zero.n_kept, 4)
        zero2 = wb.outlier_rejection([5, 5, 5, 6], method="mad")
        self.assertEqual(zero2.kept, [5.0, 5.0, 5.0])
        self.assertEqual(zero2.rejected, [6.0])
        loose = wb.outlier_rejection([10, 11, 12, 11, 10, 12, 100],
                                     method="mad", k=100.0)
        self.assertEqual(loose.n_rejected, 0)

    def test_method_none_keeps_everything(self):
        res = wb.outlier_rejection([1, 2, 3, 1000], method="none")
        self.assertEqual(res.kept, [1.0, 2.0, 3.0, 1000.0])
        self.assertEqual(res.rejected, [])
        self.assertIsNone(res.lower_fence)
        self.assertIsNone(res.k)

    def test_invalid_samples_and_parameters_rejected(self):
        for bad in ([], [float("nan")], [float("inf")], ["x"], [True], "abc"):
            with self.assertRaises(wb.BenchError):
                wb.outlier_rejection(bad)
        with self.assertRaises(wb.BenchError):
            wb.outlier_rejection([1, 2], method="zscore")
        for bad_k in (0, -1, float("nan"), "2", True):
            with self.assertRaises(wb.BenchError):
                wb.outlier_rejection([1, 2, 3], method="iqr", k=bad_k)

    def test_summarize_statistics_after_rejection(self):
        stats = wb.summarize([10, 11, 12, 11, 10, 12, 100], method="iqr")
        self.assertEqual(stats.iterations, 7)
        self.assertEqual(stats.n_kept, 6)
        self.assertEqual(stats.n_rejected, 1)
        self.assertEqual(stats.rejected_values, [100.0])
        expected = [10.0, 10.0, 11.0, 11.0, 12.0, 12.0]
        mean = sum(expected) / len(expected)
        self.assertAlmostEqual(stats.mean, mean)
        self.assertAlmostEqual(stats.median, 11.0)
        std = math.sqrt(sum((x - mean) ** 2 for x in expected) / (len(expected) - 1))
        self.assertAlmostEqual(stats.std, std)
        self.assertEqual(stats.min, 10.0)
        self.assertEqual(stats.max, 12.0)
        self.assertLessEqual(stats.p5, stats.p95)
        data = stats.as_dict()
        self.assertEqual(data["method"], "iqr")
        self.assertEqual(data["unit"], "s")
        json.dumps(data)

    def test_single_sample_summary_has_zero_std(self):
        stats = wb.summarize([0.25], method="none")
        self.assertEqual(stats.mean, 0.25)
        self.assertEqual(stats.median, 0.25)
        self.assertEqual(stats.std, 0.0)
        self.assertEqual(stats.n_kept, 1)


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_with_fake_clock_rejects_outlier(self):
        clock = FakeClock(warmup=2, durations=[0.10, 0.10, 0.10, 0.10, 9.0])
        calls = {"n": 0}

        def work():
            calls["n"] += 1

        res = wb.benchmark(work, warmup=2, iterations=5, clock=clock)
        self.assertEqual(res.name, "work")
        self.assertEqual(calls["n"], 7)         # 2 warmup + 5 iterations
        self.assertEqual(res.iterations, 5)
        for got, want in zip(res.samples, [0.10, 0.10, 0.10, 0.10, 9.0]):
            self.assertAlmostEqual(got, want)
        self.assertEqual(res.n_kept, 4)
        self.assertEqual(res.n_rejected, 1)
        self.assertAlmostEqual(res.median, 0.10)
        self.assertAlmostEqual(res.mean, 0.10)
        self.assertAlmostEqual(res.total_duration_s, 9.4)
        self.assertAlmostEqual(res.min, 0.10)
        self.assertAlmostEqual(res.max, 0.10)   # stats cover kept samples only
        d = res.as_dict()
        self.assertEqual(d["name"], "work")
        self.assertEqual(d["median"], res.median)
        self.assertEqual(d["n_rejected"], 1)

    def test_benchmark_no_outliers_and_custom_name_unit(self):
        clock = FakeClock(warmup=1, durations=[0.10, 0.11, 0.12, 0.13, 0.12])
        res = wb.benchmark(lambda: None, name="custom", warmup=1,
                           iterations=5, clock=clock, unit="ms")
        self.assertEqual(res.name, "custom")
        self.assertEqual(res.unit, "ms")
        self.assertEqual(res.n_rejected, 0)
        self.assertAlmostEqual(res.median, 0.12)
        self.assertAlmostEqual(res.min, 0.10)
        self.assertAlmostEqual(res.max, 0.13)
        self.assertAlmostEqual(res.mean, 0.58 / 5)

    def test_benchmark_validation_and_error_propagation(self):
        with self.assertRaises(wb.BenchError):
            wb.benchmark(123)
        with self.assertRaises(wb.BenchError):
            wb.benchmark(lambda: None, iterations=0)
        with self.assertRaises(wb.BenchError):
            wb.benchmark(lambda: None, warmup=-1)
        with self.assertRaises(wb.BenchError):
            wb.benchmark(lambda: None, method="bogus")
        with self.assertRaises(wb.BenchError):
            wb.benchmark(lambda: None, iterations=2, k=-3)

        def boom():
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            wb.benchmark(boom, warmup=0, iterations=2)

    def test_benchmark_rejects_negative_clock_delta(self):
        class BackwardsClock:
            def __init__(self):
                self.values = iter([5.0, 4.0, 4.0, 3.0])

            def __call__(self):
                return next(self.values)

        with self.assertRaises(wb.BenchError):
            wb.benchmark(lambda: None, warmup=0, iterations=1,
                         clock=BackwardsClock())


class CompareAndFormatTests(unittest.TestCase):
    def test_compare_statuses_and_boundaries(self):
        base = {"median": 10.0}
        ok = wb.compare_benchmarks({"median": 10.5}, base, max_regression=0.10)
        self.assertEqual(ok.status, "ok")
        self.assertFalse(ok.is_regression)
        self.assertAlmostEqual(ok.pct_change, 5.0)
        boundary = wb.compare_benchmarks({"median": 11.0}, base, max_regression=0.10)
        self.assertEqual(boundary.status, "ok")   # strictly greater than +10% regresses
        reg = wb.compare_benchmarks({"median": 12.0}, base, max_regression=0.10)
        self.assertEqual(reg.status, "regression")
        self.assertTrue(reg.is_regression)
        self.assertAlmostEqual(reg.pct_change, 20.0)
        imp = wb.compare_benchmarks({"median": 8.0}, base)
        self.assertEqual(imp.status, "improvement")
        self.assertTrue(imp.is_improvement)
        self.assertAlmostEqual(imp.pct_change, -20.0)
        json.dumps(reg.as_dict())

    def test_compare_accepts_bench_result_and_validates(self):
        clock = FakeClock(warmup=0, durations=[0.2, 0.2, 0.2])
        res = wb.benchmark(lambda: None, warmup=0, iterations=3, clock=clock)
        comp = wb.compare_benchmarks(res, 0.1)
        self.assertEqual(comp.ratio, 2.0)
        self.assertEqual(comp.status, "regression")
        for bad_base in (0, -1, float("nan"), {"median": "x"}):
            with self.assertRaises(wb.BenchError):
                wb.compare_benchmarks(res, bad_base)
        with self.assertRaises(wb.BenchError):
            wb.compare_benchmarks(res, 0.1, max_regression=-0.1)

    def test_format_table_contains_headers_and_rows(self):
        c1 = FakeClock(warmup=0, durations=[0.1, 0.1, 0.1])
        c2 = FakeClock(warmup=0, durations=[0.2, 0.2, 0.2, 0.2, 0.21, 5.0])
        r1 = wb.benchmark(lambda: None, name="alpha", warmup=0,
                          iterations=3, clock=c1)
        r2 = wb.benchmark(lambda: None, name="beta_long", warmup=0,
                          iterations=6, clock=c2)
        table = wb.format_table([r1, r2])
        lines = table.splitlines()
        self.assertEqual(len(lines), 4)
        for token in ("Name", "Median", "P95", "Rejected", "alpha", "beta_long"):
            self.assertIn(token, table)
        self.assertIn("1", lines[3].split()[-1])   # beta rejected the 5.0 spike
        with self.assertRaises(wb.BenchError):
            wb.format_table([])


class NativeWhBenchTests(unittest.TestCase):
    def test_bench_wh_real_program_and_token_check(self):
        res = wb.bench_wh(WH_GOOD, warmup=1, iterations=3, token="BENCH_OK")
        self.assertEqual(res.iterations, 3)
        self.assertEqual(res.name[:3], "wh:")
        self.assertGreater(res.median, 0.0)
        self.assertEqual(res.n_kept + res.n_rejected, 3)
        with self.assertRaises(wb.BenchError):
            wb.bench_wh(WH_GOOD, warmup=0, iterations=2, token="WRONG_OK")
        with self.assertRaises(wb.BenchError):
            wb.bench_wh(WH_BAD, warmup=0, iterations=2)
        with self.assertRaises(wb.BenchError):
            wb.bench_wh("   ")
        with self.assertRaises(wb.BenchError):
            wb.bench_wh(WH_GOOD, iterations=0)

    def test_bench_wh_file_and_missing_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "good.wh"
            p.write_text(WH_GOOD, encoding="utf-8")
            res = wb.bench_wh_file(p, warmup=1, iterations=2, token="BENCH_OK")
            self.assertEqual(res.name, str(p))
            self.assertEqual(res.iterations, 2)
            with self.assertRaises(wb.BenchError):
                wb.bench_wh_file(Path(td) / "missing.wh")


class CliTests(unittest.TestCase):
    def _write(self, td, name, src):
        p = Path(td) / name
        p.write_text(src, encoding="utf-8")
        return p

    def test_cli_single_file_json_and_out(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write(td, "good.wh", WH_GOOD)
            out = Path(td) / "bench.json"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wb.main(["--json", "--warmup", "1", "--iterations", "2",
                              "--out", str(out), str(p)])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload["results"]), 1)
            res = payload["results"][0]
            self.assertEqual(res["name"], str(p))
            self.assertEqual(res["iterations"], 2)
            self.assertEqual(res["unit"], "s")
            self.assertGreater(res["median"], 0.0)
            saved = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(saved["results"][0]["median"], res["median"])

    def test_cli_text_table_output(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write(td, "good.wh", WH_GOOD)
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wb.main(["--warmup", "0", "--iterations", "2", str(p)])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("Name", text)
            self.assertIn("Median", text)
            self.assertIn(str(p), text)

    def test_cli_baseline_regression_gate(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._write(td, "good.wh", WH_GOOD)
            base_file = Path(td) / "base.json"
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wb.main(["--json", "--warmup", "0", "--iterations", "2",
                              "--out", str(base_file), str(p)])
            self.assertEqual(rc, 0)
            # Huge tolerance: current run is not a regression vs previous run.
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wb.main(["--json", "--warmup", "0", "--iterations", "2",
                              "--baseline", str(base_file),
                              "--max-regression", "100.0", str(p)])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertIn("comparisons", payload)
            self.assertFalse(payload["regression"])
            self.assertIn(payload["comparisons"][0]["status"], ("ok", "improvement"))

            # Forge a tiny baseline median -> current run is >10% slower => regression.
            base = json.loads(base_file.read_text(encoding="utf-8"))
            base["results"][0]["median"] = 1e-9
            reg_file = Path(td) / "reg_base.json"
            reg_file.write_text(json.dumps(base), encoding="utf-8")
            buf = StringIO()
            with redirect_stdout(buf):
                rc = wb.main(["--json", "--warmup", "0", "--iterations", "2",
                              "--baseline", str(reg_file), str(p)])
            self.assertEqual(rc, 1)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["regression"])
            self.assertEqual(payload["comparisons"][0]["status"], "regression")

    def test_cli_errors(self):
        with tempfile.TemporaryDirectory() as td:
            err = StringIO()
            with redirect_stderr(err):
                rc = wb.main([str(Path(td) / "missing.wh")])
            self.assertEqual(rc, 2)
            self.assertIn("error:", err.getvalue())

            p = self._write(td, "good.wh", WH_GOOD)
            err = StringIO()
            with redirect_stderr(err):
                rc = wb.main(["--baseline", str(Path(td) / "nope.json"), str(p)])
            self.assertEqual(rc, 2)

            bad_base = Path(td) / "bad.json"
            bad_base.write_text('{"nope": 1}', encoding="utf-8")
            err = StringIO()
            with redirect_stderr(err):
                rc = wb.main(["--baseline", str(bad_base), str(p)])
            self.assertEqual(rc, 2)

    def test_module_token(self):
        self.assertEqual(wb.PASS_TOKEN, "WHISP2_098_OK")


if __name__ == "__main__":
    unittest.main()
