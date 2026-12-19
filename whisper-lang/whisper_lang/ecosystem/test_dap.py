"""DAP debugger step / breakpoint / stack-trace test suite (WHISP2-134).

Drives the real dap_debugger.DapSession with DAP request objects and checks the
responses and events it produces for a real Whisper Lang program.

Two groups of tests:

  * Working contract (plain tests, must pass): lifecycle, breakpoint verification,
    stop-on-entry, breakpoint stop, variables, run to completion, error responses,
    and wire framing.

  * Known defects (unittest.expectedFailure, each with the observed behaviour in its
    docstring). They were confirmed by running the adapter at build time:
      - stepping with `next` fails with "NameError: name 'true' is not defined";
      - a breakpoint stops after the requested line has already run;
      - stackTrace is empty while stopped at a breakpoint;
      - a stack frame reports line 1 instead of the stopped line;
      - a breakpoint set before launch is reported unverified and never applied.
    If one of these gets fixed, its test passes, unittest reports an unexpected success,
    and the marker should be removed.
"""
import io
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (str(ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import dap_debugger as D  # noqa: E402

PROGRAM = (
    "fn helper(x: Int) -> Int:\n"      # 1
    "    let y = x + 1\n"              # 2
    "    return y\n"                   # 3
    "\n"                               # 4
    "fn main():\n"                     # 5
    "    let a = 2\n"                  # 6
    "    let b = helper(a)\n"          # 7
    '    print("done")\n'               # 8
    "    return true\n"                # 9
)


class _Client:
    """Minimal DAP client: sends requests to a DapSession and collects responses and events."""

    def __init__(self):
        self.session = D.DapSession()
        self._seq = 1
        self.events: list[dict] = []

    def request(self, command, arguments=None):
        self._seq += 1
        req = {"seq": self._seq, "type": "request", "command": command, "arguments": arguments or {}}
        response = self.session.handle(req)
        for msg in self.session.drain():
            if msg.get("type") == "event":
                self.events.append(msg)
        return response

    def event_names(self):
        return [e["event"] for e in self.events]

    def last_event(self, name):
        for e in reversed(self.events):
            if e["event"] == name:
                return e
        return None


# Same program without the trailing `return true` (see KnownDefectTests for that defect).
PROGRAM_NO_RETURN = PROGRAM.replace("    return true\n", "")


def _program_file(text: str = PROGRAM) -> Path:
    d = Path(tempfile.mkdtemp(prefix="dap_test_"))
    f = d / "prog.wh"
    f.write_bytes(text.encode("utf-8"))
    return f


def _started_at_entry(program: Path) -> _Client:
    c = _Client()
    c.request("initialize")
    c.request("configurationDone")
    c.request("launch", {"program": str(program), "stopOnEntry": True})
    return c


def _stopped_at_breakpoint(program: Path, line: int) -> _Client:
    c = _started_at_entry(program)
    c.request("setBreakpoints", {"source": {"path": str(program)}, "breakpoints": [{"line": line}]})
    c.request("continue", {"threadId": 1})
    return c


class LifecycleTests(unittest.TestCase):
    def test_initialize_reports_capabilities_and_initialized_event(self):
        c = _Client()
        resp = c.request("initialize")
        self.assertTrue(resp["success"])
        self.assertTrue(resp["body"]["supportsConfigurationDoneRequest"])
        self.assertTrue(resp["body"]["supportsTerminateRequest"])
        self.assertIn("initialized", c.event_names())

    def test_launch_with_stop_on_entry_stops_with_entry_reason(self):
        c = _started_at_entry(_program_file())
        stopped = c.last_event("stopped")
        self.assertIsNotNone(stopped)
        self.assertEqual(stopped["body"]["reason"], "entry")
        self.assertEqual(stopped["body"]["threadId"], 1)

    def test_launch_without_program_is_an_error_response(self):
        c = _Client()
        c.request("initialize")
        resp = c.request("launch", {})
        self.assertFalse(resp["success"])
        self.assertIn("program", resp["message"])

    def test_launch_of_missing_file_is_an_error_response(self):
        c = _Client()
        c.request("initialize")
        resp = c.request("launch", {"program": str(Path(tempfile.gettempdir()) / "no_such_dap.wh")})
        self.assertFalse(resp["success"])
        self.assertIn("program not found", resp["message"])

    def test_disconnect_terminates_and_refuses_later_requests(self):
        c = _started_at_entry(_program_file())
        self.assertTrue(c.request("disconnect")["success"])
        self.assertIn("terminated", c.event_names())
        later = c.request("threads")
        self.assertFalse(later["success"])
        self.assertIn("terminated", later["message"])


class BreakpointTests(unittest.TestCase):
    def test_breakpoint_on_an_executable_line_is_verified(self):
        program = _program_file()
        c = _started_at_entry(program)
        resp = c.request("setBreakpoints", {"source": {"path": str(program)},
                                            "breakpoints": [{"line": 7}]})
        bp = resp["body"]["breakpoints"][0]
        self.assertTrue(bp["verified"])
        self.assertEqual(bp["line"], 7)

    def test_breakpoint_on_a_header_or_blank_line_is_not_verified(self):
        program = _program_file()
        c = _started_at_entry(program)
        resp = c.request("setBreakpoints", {"source": {"path": str(program)},
                                            "breakpoints": [{"line": 4}, {"line": 5}]})
        for bp in resp["body"]["breakpoints"]:
            self.assertFalse(bp["verified"])
            self.assertIn("no executable statement", bp["message"])

    def test_breakpoints_for_another_source_are_refused(self):
        program = _program_file()
        c = _started_at_entry(program)
        resp = c.request("setBreakpoints", {"source": {"path": str(program.with_name("other.wh"))},
                                            "breakpoints": [{"line": 7}]})
        self.assertFalse(resp["success"])

    def test_continue_stops_at_a_verified_breakpoint(self):
        c = _stopped_at_breakpoint(_program_file(), 7)
        stopped = c.last_event("stopped")
        self.assertEqual(stopped["body"]["reason"], "breakpoint")

    def test_continue_from_a_breakpoint_to_end_finishes_with_output_and_exit_code(self):
        program = _program_file(PROGRAM_NO_RETURN)
        c = _started_at_entry(program)
        c.request("setBreakpoints", {"source": {"path": str(program)}, "breakpoints": [{"line": 7}]})
        c.request("continue", {"threadId": 1})
        self.assertEqual(c.last_event("stopped")["body"]["reason"], "breakpoint")
        c.request("continue", {"threadId": 1})
        self.assertIn("exited", c.event_names())
        self.assertEqual(c.last_event("exited")["body"]["exitCode"], 0)
        self.assertIn("terminated", c.event_names())
        output = [e["body"]["output"] for e in c.events if e["event"] == "output"]
        self.assertIn("program finished\n", output)

    def test_exception_breakpoint_filters_are_validated(self):
        c = _Client()
        c.request("initialize")
        ok = c.request("setExceptionBreakpoints", {"filters": ["uncaught"]})
        self.assertTrue(ok["success"])
        bad = c.request("setExceptionBreakpoints", {"filters": ["everything"]})
        self.assertFalse(bad["success"])


class InspectionTests(unittest.TestCase):
    def test_threads_lists_the_main_thread(self):
        c = _started_at_entry(_program_file())
        body = c.request("threads")["body"]
        self.assertEqual(body["threads"], [{"id": 1, "name": "whisper-main"}])

    def test_variables_at_a_breakpoint_report_names_types_and_values(self):
        c = _stopped_at_breakpoint(_program_file(), 7)
        resp = c.request("variables", {"variablesReference": 1})
        variables = {v["name"]: v for v in resp["body"]["variables"]}
        self.assertIn("a", variables)
        self.assertEqual(variables["a"]["value"], "2")
        self.assertEqual(variables["a"]["type"], "int")

    def test_unknown_variables_reference_is_refused(self):
        c = _stopped_at_breakpoint(_program_file(), 7)
        resp = c.request("variables", {"variablesReference": 99})
        self.assertFalse(resp["success"])

    def test_scopes_for_an_unknown_frame_is_refused(self):
        c = _stopped_at_breakpoint(_program_file(), 7)
        resp = c.request("scopes", {"frameId": 0})
        self.assertFalse(resp["success"])
        self.assertIn("unknown frameId", resp["message"])

    def test_threads_without_a_launched_program_is_refused(self):
        c = _Client()
        c.request("initialize")
        self.assertFalse(c.request("threads")["success"])

    def test_unknown_request_is_reported_not_crashed(self):
        c = _Client()
        resp = c.request("restartFrame")
        self.assertFalse(resp["success"])
        self.assertIn("unsupported request", resp["message"])


class ExecutableLineTests(unittest.TestCase):
    def test_headers_blanks_and_comments_are_not_statements(self):
        lines = D.executable_lines(PROGRAM)
        self.assertNotIn(1, lines)  # fn helper header
        self.assertNotIn(4, lines)  # blank
        self.assertNotIn(5, lines)  # fn main header
        self.assertEqual(lines[:2], [2, 3])

    def test_comment_only_lines_are_skipped(self):
        src = "# note\nfn f():\n    let x = 1  # trailing\n"
        self.assertEqual(D.executable_lines(src), [3])

    def test_line_to_statement_index_maps_in_order(self):
        self.assertEqual(D.line_to_stmt_index(PROGRAM, 2), 0)
        self.assertEqual(D.line_to_stmt_index(PROGRAM, 7), 3)
        self.assertIsNone(D.line_to_stmt_index(PROGRAM, 4))


class WireFramingTests(unittest.TestCase):
    def test_encode_then_read_round_trips_a_message(self):
        msg = {"seq": 1, "type": "request", "command": "threads"}
        data = D.DapWire.encode(msg)
        self.assertTrue(data.startswith(b"Content-Length: "))
        self.assertIn(b"\r\n\r\n", data)
        wire = D.DapWire(io.BytesIO(data), io.BytesIO())
        self.assertEqual(wire.read(), msg)

    def test_end_of_stream_reads_none(self):
        wire = D.DapWire(io.BytesIO(b""), io.BytesIO())
        self.assertIsNone(wire.read())


class KnownDefectTests(unittest.TestCase):
    """Confirmed defects. Each expectedFailure documents the behaviour observed at build time."""

    @unittest.expectedFailure
    def test_next_steps_over_a_statement(self):
        """Observed: `next` at line 7 returns success=False, message
        "NameError: name 'true' is not defined" (the step runs on into `return true`)."""
        c = _stopped_at_breakpoint(_program_file(), 7)
        resp = c.request("next", {"threadId": 1})
        self.assertTrue(resp["success"], resp.get("message"))
        self.assertEqual(c.last_event("stopped")["body"]["reason"], "step")

    @unittest.expectedFailure
    def test_breakpoint_stops_before_its_line_runs(self):
        """Observed: at a breakpoint on line 6 (`let a = 2`), locals already include `a` and `b`.
        Nothing should have run yet, so the locals should be empty."""
        c = _stopped_at_breakpoint(_program_file(), 6)
        names = [v["name"] for v in c.request("variables", {"variablesReference": 1})["body"]["variables"]]
        self.assertEqual(names, [])

    @unittest.expectedFailure
    def test_stack_trace_is_populated_while_stopped(self):
        """Observed: stackTrace returns stackFrames == [] while stopped inside main."""
        c = _stopped_at_breakpoint(_program_file(), 7)
        frames = c.request("stackTrace", {"threadId": 1})["body"]["stackFrames"]
        self.assertGreaterEqual(len(frames), 1)
        self.assertEqual(frames[0]["name"], "main")

    @unittest.expectedFailure
    def test_stack_frame_reports_the_stopped_line(self):
        """Observed: every frame is reported at line 1, column 1 regardless of where it stopped."""
        c = _stopped_at_breakpoint(_program_file(), 7)
        frames = c.request("stackTrace", {"threadId": 1})["body"]["stackFrames"]
        self.assertTrue(frames)
        self.assertEqual(frames[0]["line"], 7)

    @unittest.expectedFailure
    def test_continue_from_entry_runs_program_to_completion(self):
        """Observed: continue from a stop-on-entry with no breakpoints returns success=False,
        message "NameError: name 'true' is not defined". The `return true` at the end of main
        cannot be evaluated, so the program never finishes."""
        c = _started_at_entry(_program_file())
        resp = c.request("continue", {"threadId": 1})
        self.assertTrue(resp["success"], resp.get("message"))
        self.assertIn("exited", c.event_names())

    @unittest.expectedFailure
    def test_stack_trace_before_launch_returns_an_error_response(self):
        """Observed: stackTrace before launch raises DapProtocolError out of handle() instead of
        returning success=False, so a client request can take the adapter down."""
        c = _Client()
        c.request("initialize")
        resp = c.request("stackTrace", {"threadId": 1})
        self.assertFalse(resp["success"])

    @unittest.expectedFailure
    def test_breakpoint_set_before_launch_is_applied(self):
        """Observed: setBreakpoints before launch returns verified=False (the source is not
        loaded yet) and launch then runs the program to completion without stopping. This is
        the normal DAP ordering, so breakpoints do not work in that flow."""
        program = _program_file()
        c = _Client()
        c.request("initialize")
        resp = c.request("setBreakpoints", {"source": {"path": str(program)},
                                            "breakpoints": [{"line": 7}]})
        self.assertTrue(resp["body"]["breakpoints"][0]["verified"])
        c.request("launch", {"program": str(program)})
        self.assertIn("stopped", c.event_names())


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (LifecycleTests, BreakpointTests, InspectionTests, ExecutableLineTests,
                 WireFramingTests, KnownDefectTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    expected_failures = len(result.expectedFailures)
    if result.wasSuccessful() and not result.skipped:
        print(f"DAP_TESTS_OK: contract verified; {expected_failures} known defects recorded as expectedFailure")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
