"""Tests for apex/mcp_client/tool_dispatcher.py (APEX2-036-R2).

Run:  python -I apex\\mcp_client\\test_tool_dispatcher.py   (prints APEX2-036-R2 PASS)
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client.tool_dispatcher import (  # noqa: E402
    MCPCallError,
    ToolCallDispatcher,
)


class FakeTransport:
    """Records every payload and replies using a user-supplied function."""

    def __init__(self, reply_fn):
        self.reply_fn = reply_fn
        self.sent = []
        self.timeouts = []

    def request(self, payload, timeout):
        self.sent.append(payload)
        self.timeouts.append(timeout)
        return self.reply_fn(payload)


def ok_text(text):
    def reply(p):
        return {
            "jsonrpc": "2.0",
            "id": p["id"],
            "result": {"content": [{"type": "text", "text": text}], "isError": False},
        }
    return reply


class HappyPathTests(unittest.TestCase):
    def test_request_shape_is_tools_call(self):
        t = FakeTransport(ok_text("done"))
        d = ToolCallDispatcher(t, known_tools=["search"])
        d.dispatch("search", {"q": "gold"})
        payload = t.sent[0]
        self.assertEqual(payload["jsonrpc"], "2.0")
        self.assertEqual(payload["method"], "tools/call")
        self.assertEqual(payload["params"], {"name": "search", "arguments": {"q": "gold"}})

    def test_success_returns_text_and_content(self):
        d = ToolCallDispatcher(FakeTransport(ok_text("hello")))
        res = d.dispatch("greet")
        self.assertTrue(res.ok)
        self.assertIsNone(res.kind)
        self.assertEqual(res.text, "hello")
        self.assertEqual(res.content[0]["type"], "text")

    def test_missing_arguments_default_to_empty_object(self):
        t = FakeTransport(ok_text("x"))
        ToolCallDispatcher(t).dispatch("ping")
        self.assertEqual(t.sent[0]["params"]["arguments"], {})

    def test_request_ids_increase_monotonically(self):
        t = FakeTransport(ok_text("x"))
        d = ToolCallDispatcher(t)
        ids = [d.dispatch("a").request_id for _ in range(3)]
        self.assertEqual(ids, [1, 2, 3])

    def test_default_and_per_call_timeouts_reach_transport(self):
        t = FakeTransport(ok_text("x"))
        d = ToolCallDispatcher(t, default_timeout=12.5)
        d.dispatch("a")
        d.dispatch("a", timeout=3)
        self.assertEqual(t.timeouts, [12.5, 3.0])


class ValidationTests(unittest.TestCase):
    def test_unknown_tool_never_reaches_transport(self):
        t = FakeTransport(ok_text("x"))
        res = ToolCallDispatcher(t, known_tools=["a"]).dispatch("b")
        self.assertEqual((res.ok, res.kind), (False, "unknown_tool"))
        self.assertEqual(t.sent, [])

    def test_empty_or_non_string_name_is_invalid(self):
        t = FakeTransport(ok_text("x"))
        d = ToolCallDispatcher(t)
        for bad in ("", "   ", None, 7):
            res = d.dispatch(bad)
            self.assertEqual(res.kind, "invalid_arguments", bad)
        self.assertEqual(t.sent, [])

    def test_non_object_arguments_are_invalid(self):
        t = FakeTransport(ok_text("x"))
        d = ToolCallDispatcher(t)
        for bad in (["a"], "x", 3):
            res = d.dispatch("tool", bad)
            self.assertEqual(res.kind, "invalid_arguments")
        self.assertEqual(t.sent, [])

    def test_non_positive_timeout_is_invalid(self):
        t = FakeTransport(ok_text("x"))
        res = ToolCallDispatcher(t).dispatch("tool", timeout=0)
        self.assertEqual(res.kind, "invalid_arguments")
        self.assertEqual(t.sent, [])

    def test_constructor_rejects_non_positive_default_timeout(self):
        with self.assertRaises(ValueError):
            ToolCallDispatcher(FakeTransport(ok_text("x")), default_timeout=0)


class FailureTests(unittest.TestCase):
    def test_timeout_from_transport_is_structured(self):
        def boom(_payload, _timeout):
            raise TimeoutError()
        t = FakeTransport(lambda p: None)
        t.request = boom
        res = ToolCallDispatcher(t).dispatch("slow", timeout=2)
        self.assertEqual(res.kind, "timeout")
        self.assertIn("2s", res.message)
        self.assertIsNotNone(res.request_id)

    def test_other_transport_exception_is_transport_error(self):
        def broken(_payload, _timeout):
            raise ConnectionResetError("socket closed")
        t = FakeTransport(lambda p: None)
        t.request = broken
        res = ToolCallDispatcher(t).dispatch("x")
        self.assertEqual(res.kind, "transport_error")
        self.assertIn("ConnectionResetError", res.message)

    def test_jsonrpc_error_object_is_rpc_error_with_code(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"],
                    "error": {"code": -32602, "message": "Invalid params"}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("x")
        self.assertEqual((res.kind, res.code, res.message), ("rpc_error", -32602, "Invalid params"))

    def test_tool_is_error_carries_text_message(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"],
                    "result": {"isError": True,
                               "content": [{"type": "text", "text": "disk full"}]}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("write")
        self.assertEqual(res.kind, "tool_error")
        self.assertEqual(res.message, "disk full")
        self.assertFalse(res.ok)

    def test_tool_is_error_without_text_gets_default_message(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"],
                    "result": {"isError": True, "content": []}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("write")
        self.assertEqual(res.message, "tool reported an error")

    def test_wrong_response_id_is_protocol_error(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"] + 99, "result": {"content": []}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("x")
        self.assertEqual(res.kind, "protocol_error")
        self.assertIn("does not match", res.message)

    def test_non_jsonrpc_response_is_protocol_error(self):
        for bad in (None, "text", {"id": 1, "result": {"content": []}}):
            res = ToolCallDispatcher(FakeTransport(lambda p, b=bad: b)).dispatch("x")
            self.assertEqual(res.kind, "protocol_error", bad)

    def test_result_without_content_list_is_protocol_error(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"], "result": {"content": "oops"}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("x")
        self.assertEqual(res.kind, "protocol_error")

    def test_non_dict_error_object_is_protocol_error(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"], "error": "bad"}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("x")
        self.assertEqual(res.kind, "protocol_error")

    def test_non_integer_error_code_is_dropped_not_guessed(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"], "error": {"code": "E1", "message": "m"}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("x")
        self.assertEqual(res.kind, "rpc_error")
        self.assertIsNone(res.code)


class RaiseForErrorTests(unittest.TestCase):
    def test_raise_for_error_raises_with_kind_and_tool(self):
        def reply(p):
            return {"jsonrpc": "2.0", "id": p["id"], "error": {"code": -1, "message": "nope"}}
        res = ToolCallDispatcher(FakeTransport(reply)).dispatch("mytool")
        with self.assertRaises(MCPCallError) as ctx:
            res.raise_for_error()
        self.assertEqual(ctx.exception.kind, "rpc_error")
        self.assertEqual(ctx.exception.tool, "mytool")
        self.assertEqual(ctx.exception.code, -1)

    def test_raise_for_error_returns_self_on_success(self):
        res = ToolCallDispatcher(FakeTransport(ok_text("v"))).dispatch("x")
        self.assertIs(res.raise_for_error(), res)


class ConcurrencyTests(unittest.TestCase):
    def test_ids_are_unique_under_threads(self):
        import threading
        t = FakeTransport(ok_text("x"))
        d = ToolCallDispatcher(t)
        ids = []
        lock = threading.Lock()

        def work():
            for _ in range(50):
                rid = d._allocate_id()
                with lock:
                    ids.append(rid)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(len(ids), 400)
        self.assertEqual(len(set(ids)), 400)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-036-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
