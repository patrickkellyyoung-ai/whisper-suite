"""Tests for graceful backpressure: admission gate logic and live HTTP 429 behaviour."""
import json
import os
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import backpressure as B  # noqa: E402


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class GateLogicTests(unittest.TestCase):
    def test_admits_up_to_inflight_limit(self):
        g = B.BackpressureGate(max_inflight=2, max_queue=0)
        a1, t1 = g.acquire()
        a2, t2 = g.acquire()
        self.assertTrue(a1.admitted and a2.admitted)
        self.assertEqual(g.inflight, 2)
        g.release(t1)
        g.release(t2)
        self.assertEqual(g.inflight, 0)

    def test_refuses_when_full_and_no_queue(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=0)
        _, tok = g.acquire()
        adm, none_tok = g.acquire()
        self.assertFalse(adm.admitted)
        self.assertIsNone(none_tok)
        self.assertGreaterEqual(adm.retry_after, 1)
        self.assertEqual(g.rejected, 1)
        g.release(tok)

    def test_queued_request_admitted_after_release(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=1)
        _, tok = g.acquire()
        result = {}

        def waiter():
            result["adm"], result["tok"] = g.acquire(timeout=2)

        th = threading.Thread(target=waiter)
        th.start()
        time.sleep(0.1)
        self.assertEqual(g.waiting, 1)
        g.release(tok)
        th.join(2)
        self.assertTrue(result["adm"].admitted)
        g.release(result["tok"])

    def test_queue_timeout_refuses_with_retry_after(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=1)
        _, tok = g.acquire()
        adm, none_tok = g.acquire(timeout=0.05)
        self.assertFalse(adm.admitted)
        self.assertIsNone(none_tok)
        g.release(tok)

    def test_retry_after_grows_with_backlog(self):
        clock = FakeClock()
        g = B.BackpressureGate(max_inflight=1, max_queue=0, max_retry_after=1000, clock=clock)
        g._avg_service = 10.0
        _, tok = g.acquire()
        adm_small, _ = g.acquire()
        g._inflight += 4  # simulate a deeper backlog for the estimate
        adm_big, _ = g.acquire()
        g._inflight -= 4
        self.assertGreater(adm_big.retry_after, adm_small.retry_after)
        g.release(tok)

    def test_retry_after_capped(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=0, max_retry_after=5)
        g._avg_service = 1000.0
        _, tok = g.acquire()
        adm, _ = g.acquire()
        self.assertEqual(adm.retry_after, 5)
        g.release(tok)

    def test_release_unknown_token_rejected(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=0)
        with self.assertRaises(KeyError):
            g.release(999)

    def test_double_release_rejected(self):
        g = B.BackpressureGate(max_inflight=1, max_queue=0)
        _, tok = g.acquire()
        g.release(tok)
        with self.assertRaises(KeyError):
            g.release(tok)

    def test_service_time_updates_estimate(self):
        clock = FakeClock()
        g = B.BackpressureGate(max_inflight=1, max_queue=0, clock=clock)
        before = g._avg_service
        _, tok = g.acquire()
        clock.t = 20.0
        g.release(tok)
        self.assertGreater(g._avg_service, before)

    def test_validation(self):
        with self.assertRaises(ValueError):
            B.BackpressureGate(0, 0)
        with self.assertRaises(ValueError):
            B.BackpressureGate(1, -1)
        with self.assertRaises(ValueError):
            B.BackpressureGate(1, 0, max_retry_after=0)


class HttpTests(unittest.TestCase):
    def _serve(self, gate, handler, queue_timeout=0.0):
        server = B.make_server(gate, handler, queue_timeout=queue_timeout)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return server, server.server_address[1]

    def _post(self, port, body=b"{}", timeout=5):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/", data=body, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, r.headers, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, e.headers, json.loads(e.read())

    def test_ok_request_returns_handler_result(self):
        gate = B.BackpressureGate(max_inflight=2, max_queue=0)
        server, port = self._serve(gate, lambda p: {"echo": p})
        try:
            status, _, body = self._post(port, b'{"a": 1}')
            self.assertEqual(status, 200)
            self.assertEqual(body, {"echo": {"a": 1}})
            self.assertEqual(gate.inflight, 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_overload_returns_429_with_retry_after(self):
        gate = B.BackpressureGate(max_inflight=1, max_queue=0)
        started = threading.Event()

        def slow(_):
            started.set()
            time.sleep(0.8)
            return {"ok": True}

        server, port = self._serve(gate, slow)
        try:
            first = {}
            th = threading.Thread(target=lambda: first.update(r=self._post(port)))
            th.start()
            started.wait(2)
            status, headers, body = self._post(port)
            th.join()
            self.assertEqual(first["r"][0], 200)
            self.assertEqual(status, 429)
            self.assertIn("Retry-After", headers)
            self.assertGreaterEqual(int(headers["Retry-After"]), 1)
            self.assertEqual(body["error"], "server overloaded")
        finally:
            server.shutdown()
            server.server_close()

    def test_invalid_json_is_400_and_does_not_take_slot(self):
        gate = B.BackpressureGate(max_inflight=1, max_queue=0)
        server, port = self._serve(gate, lambda p: {"ok": True})
        try:
            status, _, _ = self._post(port, b"{bad")
            self.assertEqual(status, 400)
            self.assertEqual(gate.inflight, 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_handler_exception_releases_slot(self):
        gate = B.BackpressureGate(max_inflight=1, max_queue=0)

        def boom(_):
            raise RuntimeError("fail")

        server, port = self._serve(gate, boom)
        try:
            try:
                self._post(port)
            except Exception:  # noqa: BLE001 - server drops the connection on handler failure
                pass
            time.sleep(0.1)
            self.assertEqual(gate.inflight, 0)
        finally:
            server.shutdown()
            server.server_close()


def main() -> int:
    suite = unittest.TestSuite()
    for case in (GateLogicTests, HttpTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("BACKPRESSURE_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
