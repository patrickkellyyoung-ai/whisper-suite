"""ATLAS-157 tests. Run: python tests/test_scheduler_atlas157.py  (prints "ATLAS-157 PASS")."""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.cancellation import CancelledError  # noqa: E402
from atlas.engine.scheduler import (QueueFullError, RequestScheduler, RequestStatus,  # noqa: E402
                                    SchedulerClosedError)


class Scheduler(unittest.TestCase):
    def test_concurrent_requests_stay_isolated_and_never_mix_tokens(self):
        n = 40
        streams: dict[int, list[str]] = {}
        lock = threading.Lock()

        def make(i):
            def gen(token):
                out = []
                for k in range(25):
                    token.check()
                    out.append(f"r{i}:t{k}")
                    time.sleep(0.0005)  # let other requests interleave
                with lock:
                    streams[i] = out
                return out
            return gen
        with RequestScheduler(max_concurrency=6) as s:
            hs = [s.submit(make(i)) for i in range(n)]
            results = [h.result(10) for h in hs]
        for i, res in enumerate(results):
            self.assertEqual(res, [f"r{i}:t{k}" for k in range(25)])
            self.assertEqual(streams[i], res)
        self.assertEqual(len({h.session_id for h in hs}), n)
        self.assertEqual(len({id(h.token) for h in hs}), n)

    def test_max_concurrency_never_exceeded(self):
        live, peak, lock = [0], [0], threading.Lock()

        def work(token):
            with lock:
                live[0] += 1; peak[0] = max(peak[0], live[0])
            time.sleep(0.02)
            with lock:
                live[0] -= 1
        with RequestScheduler(max_concurrency=3) as s:
            hs = [s.submit(work) for _ in range(15)]
            [h.result(10) for h in hs]
            st = s.stats()
        self.assertLessEqual(peak[0], 3)
        self.assertEqual(peak[0], 3)  # and the pool really was used in parallel
        self.assertEqual(st["peak_running"], 3)
        self.assertEqual(st["done"], 15)

    def test_priority_then_fifo_order(self):
        order, gate = [], threading.Event()
        with RequestScheduler(max_concurrency=1) as s:
            blocker = s.submit(lambda t: gate.wait(5))
            while s.stats()["running"] == 0:
                time.sleep(0.001)
            hs = [s.submit(lambda t, n=n: order.append(n), priority=p, label=n)
                  for n, p in [("low1", 0), ("hi1", 5), ("low2", 0), ("hi2", 5), ("mid", 2)]]
            gate.set()
            [h.result(5) for h in hs]; blocker.result(5)
        self.assertEqual(order, ["hi1", "hi2", "mid", "low1", "low2"])

    def test_timestamps_recorded(self):
        ticks = iter(range(100, 1000))
        lock = threading.Lock()

        def fake_clock():  # strictly increasing, independent of OS timer resolution
            with lock:
                return float(next(ticks))
        with RequestScheduler(max_concurrency=1, clock=fake_clock) as s:
            h = s.submit(lambda t: 1)
            h.result(5)
        self.assertLess(h.submitted_at, h.started_at)
        self.assertLess(h.started_at, h.finished_at)

    def test_cancel_queued_request_never_runs(self):
        ran, gate = [], threading.Event()
        with RequestScheduler(max_concurrency=1) as s:
            s.submit(lambda t: gate.wait(5))
            while s.stats()["running"] == 0:
                time.sleep(0.001)
            victim = s.submit(lambda t: ran.append("victim"))
            keeper = s.submit(lambda t: ran.append("keeper"))
            self.assertTrue(victim.cancel("user"))
            gate.set()
            keeper.result(5)
            with self.assertRaises(CancelledError):
                victim.result(5)
        self.assertEqual(ran, ["keeper"])
        self.assertEqual(victim.status, RequestStatus.CANCELLED)

    def test_cancel_running_request_is_cooperative_and_isolated(self):
        started = threading.Event()

        def loop(token):
            started.set()
            while True:
                token.check(); time.sleep(0.001)
        with RequestScheduler(max_concurrency=2) as s:
            a = s.submit(loop)
            b = s.submit(lambda t: "b-ok")
            started.wait(5)
            a.cancel("stop")
            with self.assertRaises(CancelledError) as cm:
                a.result(5)
            self.assertEqual(b.result(5), "b-ok")
        self.assertEqual(cm.exception.reason, "stop")
        self.assertEqual((a.status, b.status), (RequestStatus.CANCELLED, RequestStatus.DONE))

    def test_timeout_cancels_request(self):
        with RequestScheduler(max_concurrency=1) as s:
            def slow(token):
                while True:
                    token.check(); time.sleep(0.001)
            h = s.submit(slow, timeout=0.05)
            with self.assertRaises(CancelledError) as cm:
                h.result(5)
        self.assertEqual(cm.exception.reason, "timeout")

    def test_failure_is_delivered_and_does_not_kill_worker(self):
        with RequestScheduler(max_concurrency=1) as s:
            bad = s.submit(lambda t: 1 / 0)
            good = s.submit(lambda t: 42)
            with self.assertRaises(ZeroDivisionError):
                bad.result(5)
            self.assertEqual(good.result(5), 42)
            self.assertEqual(bad.status, RequestStatus.FAILED)
            self.assertEqual(s.stats()["failed"], 1)

    def test_queue_limit_and_closed(self):
        gate = threading.Event()
        s = RequestScheduler(max_concurrency=1, max_queue=2)
        s.submit(lambda t: gate.wait(5))
        while s.stats()["running"] == 0:
            time.sleep(0.001)
        s.submit(lambda t: 1); s.submit(lambda t: 2)
        with self.assertRaises(QueueFullError):
            s.submit(lambda t: 3)
        gate.set(); s.shutdown()
        with self.assertRaises(SchedulerClosedError):
            s.submit(lambda t: 4)

    def test_shutdown_cancel_pending(self):
        gate = threading.Event()
        s = RequestScheduler(max_concurrency=1)
        s.submit(lambda t: gate.wait(5))
        while s.stats()["running"] == 0:
            time.sleep(0.001)
        pend = [s.submit(lambda t: "x") for _ in range(3)]
        s.shutdown(wait=False, cancel_pending=True)
        gate.set()
        for w in s._workers:
            w.join(5)
        self.assertTrue(all(p.status is RequestStatus.CANCELLED for p in pend))

    def test_result_timeout_and_bad_args(self):
        gate = threading.Event()
        with RequestScheduler(max_concurrency=1) as s:
            h = s.submit(lambda t: gate.wait(5))
            with self.assertRaises(TimeoutError):
                h.result(0.02)
            gate.set()
        for bad in (0, -1, 1.5, None):
            with self.assertRaises(ValueError):
                RequestScheduler(max_concurrency=bad)
        with self.assertRaises(ValueError):
            RequestScheduler(max_queue=0)
        with RequestScheduler() as s, self.assertRaises(TypeError):
            s.submit("not callable")


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful():
        print(f"ATLAS-157 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
