"""ATLAS-141 tests. Run: python tests/test_cuda_timer_atlas141.py  (prints "ATLAS-141 PASS").

GPU tests use the real device (tiny allocations only: the cards are shared with other workloads).
They are skipped, visibly, when CUDA is absent; the PASS token is only printed with at least the
CPU-fallback tests green, and the report states how many GPU tests actually ran.
"""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from atlas.backends.cuda_timer import CudaTimer, PhaseProfiler, time_callable  # noqa: E402
from atlas.errors import BackendFailureError  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
gpu = unittest.skipUnless(HAS_CUDA, "CUDA not available")


def gpu_sleep(cycles: int) -> None:
    torch.cuda._sleep(cycles)  # enqueues a kernel that spins on the GPU for ~cycles clock cycles


@gpu
class RealGpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.synchronize()
        gpu_sleep(1000); torch.cuda.synchronize()  # warm the context

    def test_reports_gpu_time_not_launch_time(self):
        t = CudaTimer("cuda:0")
        w0 = time.perf_counter()
        with t.region("spin") as m:
            gpu_sleep(300_000_000)  # asynchronous: enqueue returns at once
        launch_wall = (time.perf_counter() - w0) * 1000
        gpu_ms = m.elapsed_ms
        torch.cuda.synchronize()
        self.assertGreater(gpu_ms, 30.0)                 # real GPU execution time
        self.assertLess(m.launch_wall_ms, gpu_ms / 3)    # enqueue was far cheaper than execution
        self.assertLess(launch_wall, gpu_ms / 3)

    def test_gpu_time_scales_with_work(self):
        t = CudaTimer("cuda:0")
        for cycles in (100_000_000, 400_000_000):
            with t.region(f"c{cycles}"):
                gpu_sleep(cycles)
        a, b = t.elapsed_ms("c100000000")[0], t.elapsed_ms("c400000000")[0]
        self.assertTrue(3.0 < b / a < 5.0, (a, b))

    def test_agrees_with_synchronized_wall_clock(self):
        t = CudaTimer("cuda:0")
        torch.cuda.synchronize()
        w0 = time.perf_counter()
        with t.region("x") as m:
            gpu_sleep(300_000_000)
        torch.cuda.synchronize()
        wall = (time.perf_counter() - w0) * 1000
        self.assertLessEqual(m.elapsed_ms, wall + 1.0)
        self.assertGreater(m.elapsed_ms, wall * 0.5)

    def test_real_matmul_region_measured(self):
        a = torch.randn(1024, 1024, device="cuda:0"); b = torch.randn(1024, 1024, device="cuda:0")  # 8 MB total
        stats = time_callable(lambda: [a @ b for _ in range(20)], "cuda:0", warmup=2, iters=4)
        self.assertEqual(stats["backend"], "cuda_event")
        self.assertGreater(stats["min_ms"], 0.0)
        self.assertLessEqual(stats["min_ms"], stats["median_ms"])
        self.assertLessEqual(stats["median_ms"], stats["max_ms"])
        del a, b; torch.cuda.empty_cache()

    def test_phase_profiler_prefill_and_decode(self):
        p = PhaseProfiler("cuda:0")
        with p.prefill(64):
            gpu_sleep(200_000_000)
        for _ in range(8):
            with p.decode_step():
                gpu_sleep(20_000_000)
        r = p.report()
        self.assertEqual(r["backend"], "cuda_event")
        self.assertEqual((r["prefill_tokens"], r["decode_steps"], r["decode_tokens"]), (64, 8, 8))
        self.assertGreater(r["prefill_ms"], r["decode_ms_mean"] * 3)
        self.assertTrue(r["decode_ms_p50"] <= r["decode_ms_p95"])
        self.assertAlmostEqual(r["decode_ms_total"], r["decode_ms_mean"] * 8, places=6)
        self.assertGreater(r["prefill_tok_per_s"], 0)
        self.assertGreater(r["decode_tok_per_s"], 0)

    def test_exception_in_region_still_records(self):
        t = CudaTimer("cuda:0")
        with self.assertRaises(RuntimeError):
            with t.region("boom"):
                gpu_sleep(1_000_000)
                raise RuntimeError("x")
        self.assertEqual(len(t.elapsed_ms("boom")), 1)

    def test_second_gpu_is_timed_on_its_own_stream(self):
        if torch.cuda.device_count() < 2:
            self.skipTest("one GPU")
        t = CudaTimer("cuda:1")
        with torch.cuda.device(1):
            with t.region("g1"):
                gpu_sleep(200_000_000)
        self.assertGreater(t.elapsed_ms("g1")[0], 20.0)


class Fallback(unittest.TestCase):
    def test_cpu_backend_uses_perf_counter(self):
        t = CudaTimer("cpu")
        self.assertEqual(t.backend, "perf_counter")
        with t.region("sleep") as m:
            time.sleep(0.05)
        self.assertGreaterEqual(m.elapsed_ms, 45.0)
        self.assertLess(m.elapsed_ms, 500.0)

    def test_cpu_profiler_report_shape(self):
        p = PhaseProfiler("cpu")
        with p.prefill(10):
            time.sleep(0.02)
        for _ in range(3):
            with p.decode_step():
                time.sleep(0.005)
        r = p.report()
        self.assertEqual(r["backend"], "perf_counter")
        self.assertEqual(r["decode_steps"], 3)
        self.assertGreater(r["prefill_ms"], 15.0)
        self.assertTrue(r["decode_ms_p50"] >= 3.0)

    def test_auto_picks_available_backend(self):
        self.assertEqual(CudaTimer("auto").backend, "cuda_event" if HAS_CUDA else "perf_counter")

    def test_explicit_missing_cuda_device_fails_loudly(self):
        with self.assertRaises(BackendFailureError):
            CudaTimer("cuda:99")

    def test_bad_args(self):
        with self.assertRaises(ValueError):
            CudaTimer("tpu:0")
        with self.assertRaises(ValueError):
            CudaTimer("not a device")
        p = PhaseProfiler("cpu")
        with self.assertRaises(ValueError):
            with p.prefill(0):
                pass
        with self.assertRaises(ValueError):
            time_callable(lambda: None, "cpu", iters=0)

    def test_time_callable_cpu(self):
        s = time_callable(lambda: time.sleep(0.01), "cpu", warmup=1, iters=3)
        self.assertGreaterEqual(s["min_ms"], 9.0)

    def test_reset_and_empty_report(self):
        p = PhaseProfiler("cpu")
        r = p.report()
        self.assertEqual((r["prefill_ms"], r["decode_steps"], r["decode_tok_per_s"]), (0, 0, 0.0))
        p.timer.reset()


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful():
        gpu_ran = res.testsRun - len(res.skipped) - 7  # 7 CPU/fallback tests
        print(f"cuda_available={HAS_CUDA} skipped={len(res.skipped)} gpu_tests_run={gpu_ran}")
        print(f"ATLAS-141 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
