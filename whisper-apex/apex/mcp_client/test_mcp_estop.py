"""Emergency stop and MCP tool-abort integration tests.

EmergencyStop tracks every in-flight MCP call started through it. Triggering the
stop cancels all of those calls, closes the MCP transport (which terminates the
child process), and refuses any call started afterwards. The tests drive a real
child process (_echo_peer.py) through stdio_transport.StdioTransport.

Run `python -I test_mcp_estop.py` to execute the suite.

Deliverable: whisper_apex/apex/mcp_client/test_mcp_estop.py
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
import unittest
from typing import Any, Awaitable, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stdio_transport as T  # noqa: E402

PEER = os.path.join(HERE, "_echo_peer.py")


class EStopped(Exception):
    """Raised for calls aborted by the emergency stop or started after it."""


class EmergencyStop:
    def __init__(self, transport: T.StdioTransport):
        self.transport = transport
        self._tasks: set[asyncio.Task] = set()
        self._tripped = False
        self.aborted_count = 0

    @property
    def tripped(self) -> bool:
        return self._tripped

    async def call(self, method: str, params: Any = None, timeout: Optional[float] = None) -> Any:
        if self._tripped:
            raise EStopped("emergency stop engaged; call refused")
        task = asyncio.create_task(self.transport.request(method, params, timeout=timeout))
        self._tasks.add(task)
        try:
            return await task
        except asyncio.CancelledError as exc:
            if self._tripped:
                raise EStopped(f"{method} aborted by emergency stop") from exc
            raise
        finally:
            self._tasks.discard(task)

    async def trip(self) -> int:
        """Engage the stop: cancel in-flight calls and terminate the child."""
        self._tripped = True
        pending = [t for t in self._tasks if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        self.aborted_count = len(pending)
        rc = await self.transport.close(grace=0.5)
        return rc


class EStopIntegrationTests(unittest.TestCase):
    def _transport(self) -> T.StdioTransport:
        return T.StdioTransport([sys.executable, "-I", PEER], default_timeout=10.0)

    def test_trip_aborts_in_flight_slow_call_promptly(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            call = asyncio.create_task(stop.call("slow", {"seconds": 10}))
            await asyncio.sleep(0.2)
            started = time.monotonic()
            await stop.trip()
            elapsed = time.monotonic() - started
            with self.assertRaises(EStopped):
                await call
            return stop.aborted_count, elapsed
        aborted, elapsed = asyncio.run(go())
        self.assertEqual(aborted, 1)
        self.assertLess(elapsed, 3.0)

    def test_trip_terminates_child_process(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            proc = t._proc
            rc = await stop.trip()
            return proc.returncode, rc
        proc_rc, rc = asyncio.run(go())
        self.assertIsNotNone(proc_rc)
        self.assertEqual(rc, proc_rc)

    def test_calls_after_trip_are_refused(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            await stop.trip()
            await stop.call("echo", {"x": 1})
        with self.assertRaises(EStopped):
            asyncio.run(go())

    def test_normal_calls_complete_before_trip(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            result = await stop.call("echo", {"ok": True})
            await stop.trip()
            return result
        self.assertEqual(asyncio.run(go()), {"echo": {"ok": True}})

    def test_trip_is_idempotent(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            await stop.trip()
            await stop.trip()
            return stop.tripped
        self.assertTrue(asyncio.run(go()))

    def test_timeout_still_works_when_not_tripped(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            try:
                await stop.call("slow", {"seconds": 3}, timeout=0.3)
            except T.RequestTimeout:
                return "timeout"
            finally:
                await stop.trip()
            return "no-timeout"
        self.assertEqual(asyncio.run(go()), "timeout")

    def test_non_estop_cancellation_propagates(self):
        async def go():
            t = self._transport()
            await t.start()
            stop = EmergencyStop(t)
            call = asyncio.create_task(stop.call("slow", {"seconds": 10}))
            await asyncio.sleep(0.2)
            call.cancel()
            try:
                await call
            except asyncio.CancelledError:
                return "cancelled"
            finally:
                await stop.trip()
            return "not-cancelled"
        self.assertEqual(asyncio.run(go()), "cancelled")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EStopIntegrationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("MCP_ESTOP_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
