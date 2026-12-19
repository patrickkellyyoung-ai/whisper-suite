"""Tests for the DAP debug adapter (WHISP2-121-R2).

Covers the wire protocol (framing, partial reads, malformed input),
session request/response lifecycle, breakpoint mapping and hit-once
semantics, stack/variables/evaluate inspection against the live
interpreter, stepping, termination rules, and an end-to-end scripted
session through ``serve()``.
"""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ecosystem import dap_debugger as dap  # noqa: E402

PROGRAM = """fn main():
    var a: Int = 1
    var b: Int = 2
    return a + b
"""


def _request(command, seq=1, arguments=None):
    msg = {"seq": seq, "type": "request", "command": command}
    if arguments is not None:
        msg["arguments"] = arguments
    return msg


class _TrickleReader:
    """Reader that returns one byte at a time, simulating a slow socket."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    def read(self, n=-1):
        if self._pos >= len(self._data):
            return b""
        chunk = self._data[self._pos:self._pos + 1]
        self._pos += 1
        return chunk

    def readline(self):
        idx = self._data.find(b"\n", self._pos)
        if idx == -1:
            line = self._data[self._pos:]
            self._pos = len(self._data)
        else:
            line = self._data[self._pos:idx + 1]
            self._pos = idx + 1
        return line


class WireTests(unittest.TestCase):
    def test_encode_read_roundtrip_and_back_to_back(self):
        stream = io.BytesIO()
        wire = dap.DapWire(io.BytesIO(), stream)
        wire.send({"seq": 1, "type": "request", "command": "initialize"})
        wire.send({"seq": 2, "type": "request", "command": "threads"})
        raw = stream.getvalue()
        self.assertTrue(raw.startswith(b"Content-Length:"))
        reader = dap.DapWire(io.BytesIO(raw), io.BytesIO())
        self.assertEqual(reader.read()["command"], "initialize")
        self.assertEqual(reader.read()["command"], "threads")
        self.assertIsNone(reader.read())  # clean EOF

    def test_partial_reads_survive_trickle(self):
        wire_out = dap.DapWire(io.BytesIO(), io.BytesIO())
        encoded = wire_out.encode({"seq": 1, "type": "request", "command": "initialize",
                                   "arguments": {"clientID": "test"}})
        wire_in = dap.DapWire(_TrickleReader(encoded), io.BytesIO())
        self.assertEqual(wire_in.read()["arguments"], {"clientID": "test"})

    def test_malformed_inputs_raise(self):
        cases = [
            b"X-Wrong: 3\r\n\r\n{}",                      # bad header
            b"Content-Length: notanumber\r\n\r\n",        # bad length
            b"Content-Length: 4\r\n\r\nnope",             # invalid JSON
            b"Content-Length: 4\r\n\r\n[1,2]",            # not an object
            b"Content-Length: 10\r\n\r\n{}",              # truncated body
        ]
        for raw in cases:
            with self.subTest(raw=raw):
                with self.assertRaises(dap.DapProtocolError):
                    dap.DapWire(io.BytesIO(raw), io.BytesIO()).read()

    def test_encode_rejects_non_objects(self):
        with self.assertRaises(dap.DapProtocolError):
            dap.DapWire.encode([1, 2, 3])

    def test_wire_requires_streams(self):
        with self.assertRaises(dap.DapProtocolError):
            dap.DapWire(object(), io.BytesIO())


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.program = Path(self.tmp.name) / "debuggee.wh"
        self.program.write_text(PROGRAM, encoding="utf-8")
        self.session = dap.DapSession()

    def tearDown(self):
        self.tmp.cleanup()

    def _launch(self):
        self.session.handle(_request("initialize", 1))
        self.session.handle(_request("launch", 2,
                                     {"program": str(self.program), "stopOnEntry": False}))
        self.session.handle(_request("setBreakpoints", 3, {
            "source": {"path": str(self.program)},
            "breakpoints": [{"line": 3}]}))
        response = self.session.handle(_request("configurationDone", 4))
        self.assertTrue(response["success"])
        return response

    def test_initialize_responds_with_capabilities_and_event(self):
        response = self.session.handle(_request("initialize", 1))
        self.assertTrue(response["success"])
        self.assertTrue(response["body"]["supportsConfigurationDoneRequest"])
        events = [m for m in self.session.drain() if m["type"] == "event"]
        self.assertEqual([e["event"] for e in events], ["initialized"])

    def test_launch_validates_program(self):
        missing = self.session.handle(_request("launch", 1, {}))
        self.assertFalse(missing["success"])
        no_file = self.session.handle(_request("launch", 2,
                                               {"program": str(self.program) + ".nope"}))
        self.assertFalse(no_file["success"])
        self.assertIn("not found", no_file["message"])

    def test_breakpoints_map_lines_and_hit_stops(self):
        self._launch()
        debugger = self.session.debugger
        self.assertTrue(debugger.paused)
        # breakpoint on line 3 -> stmt index 1: stmt 0 ran, stmt 1 not yet
        self.assertEqual(debugger.ip, 1)
        self.assertEqual(debugger.locals, {"a": 1})
        self.assertEqual(self.session.stopped_reason(), "breakpoint")
        messages = self.session.drain()
        self.assertTrue(any(m.get("event") == "stopped"
                            and m["body"]["reason"] == "breakpoint" for m in messages))

    def test_breakpoint_verification_reflects_line_mapping(self):
        self.session.handle(_request("initialize", 1))
        self.session.handle(_request("launch", 2, {"program": str(self.program)}))
        response = self.session.handle(_request("setBreakpoints", 3, {
            "source": {"path": str(self.program)},
            "breakpoints": [{"line": 2}, {"line": 99}, {"line": 1}]}))
        self.assertTrue(response["success"])
        verified = [(b["line"], b["verified"]) for b in response["body"]["breakpoints"]]
        self.assertEqual(verified, [(2, True), (99, False), (1, False)])
        self.assertEqual(self.session.breakpoint_map(), {2: 0, 99: None, 1: None})

    def test_inspection_requests(self):
        # Break on line 4 (stmt 2) so both locals are assigned when we stop.
        self.session.handle(_request("initialize", 1))
        self.session.handle(_request("launch", 2, {"program": str(self.program)}))
        self.session.handle(_request("setBreakpoints", 3, {
            "source": {"path": str(self.program)}, "breakpoints": [{"line": 4}]}))
        self.session.handle(_request("configurationDone", 4))
        self.session.drain()
        threads = self.session.handle(_request("threads", 10))
        self.assertEqual(threads["body"]["threads"], [{"id": 1, "name": "whisper-main"}])
        stack = self.session.handle(_request("stackTrace", 11, {"threadId": 1}))
        frames = stack["body"]["stackFrames"]
        self.assertEqual(frames[0]["name"], "main")
        self.assertTrue(frames[0]["source"]["path"].endswith("debuggee.wh"))
        scopes = self.session.handle(_request("scopes", 12, {"frameId": 1}))
        self.assertEqual(scopes["body"]["scopes"][0]["variablesReference"], 1)
        variables = self.session.handle(_request("variables", 13, {"variablesReference": 1}))
        names = {v["name"]: v["value"] for v in variables["body"]["variables"]}
        self.assertEqual(names, {"a": "1", "b": "2"})
        evaluated = self.session.handle(_request("evaluate", 14, {"expression": "a + b"}))
        self.assertEqual(evaluated["body"]["result"], "3")
        bad = self.session.handle(_request("evaluate", 15, {"expression": "nonsense(("}))
        self.assertFalse(bad["success"])
        bad_frame = self.session.handle(_request("scopes", 16, {"frameId": 99}))
        self.assertFalse(bad_frame["success"])

    def test_step_then_continue_skips_current_breakpoint_and_finishes(self):
        self._launch()
        self.session.drain()
        stepped = self.session.handle(_request("next", 10))
        self.assertTrue(stepped["success"])
        self.assertFalse(self.session.debugger.finished)  # return stmt still pending
        continued = self.session.handle(_request("continue", 11))
        self.assertTrue(continued["success"])
        self.assertTrue(self.session.debugger.finished)
        events = [m["event"] for m in self.session.drain() if m["type"] == "event"]
        self.assertEqual(events, ["stopped", "output", "exited", "terminated"])
        self.assertTrue(self.session.terminated)

    def test_continue_from_breakpoint_runs_to_completion(self):
        # Two-statement body so continue has real work left after the stop.
        program = Path(self.tmp.name) / "longer.wh"
        program.write_text(
            "fn main():\n    var a: Int = 1\n    var b: Int = 2\n    var c: Int = 3\n",
            encoding="utf-8")
        session = dap.DapSession()
        session.handle(_request("initialize", 1))
        session.handle(_request("launch", 2, {"program": str(program)}))
        session.handle(_request("setBreakpoints", 3, {
            "source": {"path": str(program)}, "breakpoints": [{"line": 3}]}))
        session.handle(_request("configurationDone", 4))
        self.assertTrue(session.debugger.paused)
        self.assertFalse(session.debugger.finished)
        session.drain()
        response = session.handle(_request("continue", 5))
        self.assertTrue(response["success"])
        # the breakpoint we stopped on fires once only: run completes
        self.assertTrue(session.debugger.finished)
        events = [m["event"] for m in session.drain() if m["type"] == "event"]
        self.assertEqual(events, ["output", "exited", "terminated"])

    def test_unsupported_and_terminated_requests(self):
        self.session.handle(_request("initialize", 1))
        unsupported = self.session.handle(_request("attach", 2))
        self.assertFalse(unsupported["success"])
        self.session.handle(_request("disconnect", 3))
        self.assertTrue(self.session.terminated)
        refused = self.session.handle(_request("threads", 4))
        self.assertFalse(refused["success"])
        self.assertIn("terminated", refused["message"])

    def test_pause_and_entry_stop(self):
        session = dap.DapSession()
        session.handle(_request("initialize", 1))
        session.handle(_request("launch", 2, {"program": str(self.program),
                                             "stopOnEntry": True}))
        session.handle(_request("configurationDone", 3))
        self.assertEqual(session.stopped_reason(), "entry")
        self.assertTrue(session.debugger.paused)
        paused = session.handle(_request("pause", 4))
        self.assertTrue(paused["success"])


class ServerLoopTests(unittest.TestCase):
    def test_end_to_end_scripted_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            program = Path(tmp) / "demo.wh"
            program.write_text(PROGRAM, encoding="utf-8")
            script = [
                _request("initialize", 1),
                _request("launch", 2, {"program": str(program)}),
                _request("setBreakpoints", 3, {"source": {"path": str(program)},
                                               "breakpoints": [{"line": 2}]}),
                _request("configurationDone", 4),
                _request("threads", 5),
                _request("disconnect", 6),
            ]
            raw = b"".join(dap.DapWire.encode(r) for r in script)
            out = io.BytesIO()
            exit_code = dap.serve(io.BytesIO(raw), out)
            self.assertEqual(exit_code, 0)
            messages = []
            reader = dap.DapWire(io.BytesIO(out.getvalue()), io.BytesIO())
            while (msg := reader.read()) is not None:
                messages.append(msg)
            responses = {m["command"]: m for m in messages if m["type"] == "response"}
            self.assertTrue(responses["initialize"]["success"])
            self.assertTrue(responses["threads"]["success"])
            self.assertIn("terminated", [m.get("event") for m in messages
                                         if m["type"] == "event"])

    def test_serve_reports_protocol_errors(self):
        out = io.BytesIO()
        code = dap.serve(io.BytesIO(b"garbage without header\r\n"), out)
        self.assertEqual(code, 2)
        reader = dap.DapWire(io.BytesIO(out.getvalue()), io.BytesIO())
        message = reader.read()
        self.assertEqual(message["event"], "output")
        self.assertIn("adapter error", message["body"]["output"])


class MappingTests(unittest.TestCase):
    def test_executable_lines_and_mapping(self):
        self.assertEqual(dap.executable_lines(PROGRAM), [2, 3, 4])
        self.assertEqual(dap.line_to_stmt_index(PROGRAM, 3), 1)
        self.assertIsNone(dap.line_to_stmt_index(PROGRAM, 1))   # fn header
        self.assertIsNone(dap.line_to_stmt_index(PROGRAM, 99))  # out of range


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False)
    if result.result.wasSuccessful():
        print("WHISP2-121-R2_OK: DAP adapter frames, dispatches, breaks, inspects and terminates")
    raise SystemExit(0 if result.result.wasSuccessful() else 1)
