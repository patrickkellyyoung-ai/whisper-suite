"""Behavioural tests for stdio_transport against a real child process peer."""
import asyncio
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stdio_transport as T  # noqa: E402

PEER = os.path.join(HERE, "_echo_peer.py")


def run(coro):
    return asyncio.run(coro)


class FramingTests(unittest.TestCase):
    def test_encode_is_single_newline_terminated_line(self):
        data = T.encode_frame({"jsonrpc": "2.0", "id": 1, "method": "m"})
        self.assertTrue(data.endswith(b"\n"))
        self.assertEqual(data.count(b"\n"), 1)

    def test_encode_rejects_wrong_version(self):
        with self.assertRaises(ValueError):
            T.encode_frame({"jsonrpc": "1.0", "id": 1})

    def test_decode_round_trip_unicode(self):
        msg = {"jsonrpc": "2.0", "id": 2, "result": {"s": "héllo ✓"}}
        line = T.encode_frame(msg).rstrip(b"\n")
        self.assertEqual(T.decode_frame(line), msg)

    def test_decode_rejects_malformed_json(self):
        with self.assertRaises(T.TransportError):
            T.decode_frame(b"{not json")

    def test_decode_rejects_non_jsonrpc_object(self):
        with self.assertRaises(T.TransportError):
            T.decode_frame(b'{"id": 1}')

    def test_decode_rejects_oversize_frame(self):
        with self.assertRaises(T.TransportError):
            T.decode_frame(b"x" * (T.MAX_FRAME_BYTES + 1))


class TransportTests(unittest.TestCase):
    def test_echo_round_trip(self):
        async def go():
            async with T.StdioTransport([sys.executable, "-I", PEER], default_timeout=5) as t:
                return await t.request("echo", {"value": 42})
        self.assertEqual(run(go()), {"echo": {"value": 42}})

    def test_concurrent_requests_correlate_by_id(self):
        async def go():
            async with T.StdioTransport([sys.executable, "-I", PEER], default_timeout=5) as t:
                return await asyncio.gather(*(t.request("echo", {"i": i}) for i in range(8)))
        results = run(go())
        self.assertEqual([r["echo"]["i"] for r in results], list(range(8)))

    def test_timeout_raises_request_timeout(self):
        async def go():
            async with T.StdioTransport([sys.executable, "-I", PEER], default_timeout=5) as t:
                await t.request("slow", {"seconds": 3}, timeout=0.3)
        with self.assertRaises(T.RequestTimeout):
            run(go())

    def test_jsonrpc_error_surfaces_code_and_message(self):
        async def go():
            async with T.StdioTransport([sys.executable, "-I", PEER], default_timeout=5) as t:
                await t.request("fail")
        with self.assertRaises(T.RpcError) as ctx:
            run(go())
        self.assertEqual(ctx.exception.code, -32601)
        self.assertEqual(ctx.exception.data, {"m": "fail"})

    def test_notifications_reach_handler(self):
        seen = []

        async def handler(msg):
            seen.append(msg)

        async def go():
            async with T.StdioTransport([sys.executable, "-I", PEER], on_message=handler, default_timeout=5) as t:
                return await t.request("notify_me")
        self.assertEqual(run(go()), {"done": True})
        self.assertEqual(seen[0]["method"], "progress")

    def test_request_before_start_fails(self):
        async def go():
            t = T.StdioTransport([sys.executable, "-I", PEER])
            await t.request("echo", {})
        with self.assertRaises(T.TransportClosed):
            run(go())

    def test_empty_command_rejected(self):
        with self.assertRaises(ValueError):
            T.StdioTransport([])

    def test_child_exit_fails_pending_request(self):
        async def go():
            t = T.StdioTransport([sys.executable, "-I", "-c", "import sys; sys.exit(0)"], default_timeout=5)
            await t.start()
            try:
                await t.request("echo", {})
            finally:
                await t.close()
        with self.assertRaises(T.TransportError):
            run(go())


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("STDIO_TRANSPORT_TESTS: PASS")
    sys.exit(0 if ok else 1)
