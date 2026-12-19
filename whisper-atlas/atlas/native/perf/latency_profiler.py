"""Per-request host-wall-clock timing for native ATLAS inference."""
from __future__ import annotations

import time
import unittest
from collections.abc import Callable, Iterator
from contextlib import contextmanager

PHASES = ("prefill", "decode", "sample")
NS_PER_MS = 1_000_000


class LatencyProfiler:
    """Track non-overlapping phases and client-visible token emission.

    Start at request acceptance to include queueing in TTFT. This measures
    host wall time; asynchronous accelerators need a completion wait within a
    measured region if the caller wants that time included.
    """

    def __init__(self, clock_ns: Callable[[], int] = time.perf_counter_ns) -> None:
        self._clock = clock_ns
        self._start = self._last = clock_ns()
        self._end: int | None = None
        self._active: str | None = None
        self._first_token: int | None = None
        self._token_count = 0
        self._phases = dict.fromkeys(PHASES, 0)
        self._counts = dict.fromkeys(PHASES, 0)

    def _now(self) -> int:
        current = self._clock()
        if current < self._last:
            raise RuntimeError("Profiling clock moved backwards")
        self._last = current
        return current

    @contextmanager
    def phase(self, phase: str) -> Iterator[None]:
        if phase not in self._phases:
            raise ValueError(f"Unknown inference phase: {phase}")
        if self._end is not None or self._active is not None:
            raise RuntimeError("Cannot start a phase after finish or inside another phase")
        start = self._now()
        self._active = phase
        try:
            yield
        finally:
            self._active = None
            self._phases[phase] += self._now() - start
            self._counts[phase] += 1

    def token_emitted(self, count: int = 1) -> None:
        if type(count) is not int or count < 1:
            raise ValueError("Token count must be a positive integer")
        if self._end is not None:
            raise RuntimeError("Cannot record tokens after finish")
        if self._first_token is None:
            self._first_token = self._now()
        self._token_count += count

    def finish(self) -> dict:
        if self._active is not None:
            raise RuntimeError("Cannot finish inside an active phase")
        if self._end is None:
            self._end = self._now()
        total_ns = self._end - self._start
        return {
            "clock": "host_monotonic",
            "total_ms": total_ns / NS_PER_MS,
            "ttft_ms": (self._first_token - self._start) / NS_PER_MS if self._first_token is not None else None,
            "prefill_ms": self._phases["prefill"] / NS_PER_MS,
            "decode_ms": self._phases["decode"] / NS_PER_MS,
            "sample_ms": self._phases["sample"] / NS_PER_MS,
            "unattributed_ms": (total_ns - sum(self._phases.values())) / NS_PER_MS,
            "phase_counts": self._counts.copy(),
            "emitted_tokens": self._token_count,
        }


class ProfilerTests(unittest.TestCase):
    def test_exact_breakdown_with_repeated_and_uninstrumented_work(self):
        readings = iter([0, 3, 7, 7, 9, 10, 11, 17, 18, 19, 20])
        profiler = LatencyProfiler(lambda: next(readings) * NS_PER_MS)
        with profiler.phase("prefill"):
            pass
        with profiler.phase("sample"):
            pass
        profiler.token_emitted()
        with profiler.phase("decode"):
            pass
        with profiler.phase("sample"):
            pass
        profiler.token_emitted(2)
        expected = {
            "clock": "host_monotonic", "total_ms": 20, "ttft_ms": 10, "prefill_ms": 4,
            "decode_ms": 6, "sample_ms": 3, "unattributed_ms": 7,
            "phase_counts": {"prefill": 1, "decode": 1, "sample": 2}, "emitted_tokens": 3,
        }
        self.assertEqual(profiler.finish(), expected)
        self.assertEqual(profiler.finish(), expected)

    def test_exception_records_phase_and_request_without_token(self):
        profiler = LatencyProfiler()
        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with profiler.phase("prefill"):
                with self.assertRaisesRegex(RuntimeError, "inside another phase"):
                    with profiler.phase("sample"):
                        self.fail("Nested phase must not start")
                raise RuntimeError("generation failed")
        result = profiler.finish()
        self.assertIsNone(result["ttft_ms"])
        self.assertEqual(result["phase_counts"]["prefill"], 1)
        self.assertGreaterEqual(result["total_ms"], result["prefill_ms"])
        with self.assertRaisesRegex(RuntimeError, "after finish"):
            profiler.token_emitted()

    def test_rejects_bad_token_count_and_clock_rewind(self):
        times = iter([10, 9])
        profiler = LatencyProfiler(lambda: next(times))
        with self.assertRaises(ValueError):
            profiler.token_emitted(False)
        with self.assertRaisesRegex(RuntimeError, "backwards"):
            profiler.token_emitted()


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProfilerTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_142_R2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
