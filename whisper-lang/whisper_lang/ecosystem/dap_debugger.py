"""WHISP2-121-R2: Debug Adapter Protocol (DAP) breakpoints & variable inspection.

A real Debug Adapter for Whisper Lang v2.0 on top of the shipped
standalone debugger (``whisper_lang.tools.debugger.WhisperDebugger``,
which steps the interpreter statement by statement):

* **Wire protocol** (:class:`DapWire`): the DAP base protocol over
  any binary stream pair — ``Content-Length: N\\r\\n\\r\\n`` headers,
  exact-N body reads (survives partial reads), back-to-back messages,
  and hard errors on malformed headers instead of silent corruption.
* **Session** (:class:`DapSession`): request dispatch with per-
  request seq tracking and ``success``/``message``/``body``
  responses, unknown-request errors, and the standard event stream
  (``initialized`` on initialize, ``stopped`` on breakpoint/step/
  pause/entry, ``output``, ``exited``/``terminated`` at the end).
* **Debugger integration**: ``launch`` parses and runs a program
  under the real interpreter; ``setBreakpoints`` maps source lines to
  statement indices (verified false when a line cannot map into the
  entry body), ``threads``/``stackTrace``/``scopes``/``variables``
  expose the live call stack and locals, ``continue``/``next``/
  ``pause``/``evaluate`` drive execution, ``disconnect`` terminates.

The adapter is transport-agnostic (tests drive it in memory); the
CLI entry point speaks DAP over stdio for an IDE/VSCode client.
"""
from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.parser import parse_program
from whisper_lang.tools.debugger import WhisperDebugger

TOKEN = "WHISP2-121-R2_OK"

FRAME_HEADER = b"Content-Length:"


class DapProtocolError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Wire protocol
# ---------------------------------------------------------------------------

class DapWire:
    """Content-Length framed JSON messages over a binary read/write pair."""

    def __init__(self, reader, writer):
        if not hasattr(reader, "read") or not hasattr(writer, "write"):
            raise DapProtocolError("reader must be readable and writer writable")
        self._reader = reader
        self._writer = writer

    @staticmethod
    def encode(message: Dict[str, Any]) -> bytes:
        if not isinstance(message, dict):
            raise DapProtocolError("DAP messages must be JSON objects")
        body = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        encoded = body.encode("utf-8")
        return FRAME_HEADER + b" " + str(len(encoded)).encode("ascii") + b"\r\n\r\n" + encoded

    def send(self, message: Dict[str, Any]) -> None:
        self._writer.write(self.encode(message))
        flush = getattr(self._writer, "flush", None)
        if flush:
            flush()

    def _read_exact(self, count: int) -> bytes:
        chunks = []
        remaining = count
        while remaining > 0:
            chunk = self._reader.read(remaining)
            if not chunk:
                raise DapProtocolError(
                    f"connection closed: wanted {count} bytes, got {count - remaining}")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def read(self) -> Optional[Dict[str, Any]]:
        """Read one message; None on clean EOF before a header starts."""
        line = self._reader.readline()
        if not line:
            return None
        if not line.startswith(FRAME_HEADER):
            raise DapProtocolError(f"malformed DAP header line: {line[:80]!r}")
        try:
            length = int(line.split(b":", 1)[1].strip())
        except (IndexError, ValueError) as exc:
            raise DapProtocolError(f"bad Content-Length in {line!r}") from exc
        if length < 0:
            raise DapProtocolError(f"negative Content-Length {length}")
        separator = self._reader.readline()
        if separator not in (b"\r\n", b"\n"):
            raise DapProtocolError(f"missing blank line after header, got {separator!r}")
        body = self._read_exact(length)
        try:
            message = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DapProtocolError(f"invalid JSON body: {exc}") from exc
        if not isinstance(message, dict):
            raise DapProtocolError("DAP message body must be a JSON object")
        return message


# ---------------------------------------------------------------------------
# Debuggee mapping
# ---------------------------------------------------------------------------

def executable_lines(source: str) -> List[int]:
    """Source lines that become statements (skip blanks, comments, headers).

    Whisper statement dataclasses carry no line numbers, so the adapter
    maps DAP source lines onto statement indices by counting
    statement-bearing lines in order. Function headers and closing
    braces are not statements.
    """
    lines: List[int] = []
    for number, raw in enumerate(source.splitlines(), start=1):
        text = raw.split("#", 1)[0].strip()
        if not text:
            continue
        if text.startswith(("fn ", "fun ")) and text.endswith((":", ")")):
            continue
        if text in ("}", "):"):
            continue
        lines.append(number)
    return lines


def line_to_stmt_index(source: str, line: int) -> Optional[int]:
    mapping = executable_lines(source)
    try:
        return mapping.index(int(line))
    except ValueError:
        return None


@dataclass
class LaunchConfig:
    program: str                       # path to the .wh file
    entry: str = "main"
    stop_on_entry: bool = False
    cwd: str = ""


# ---------------------------------------------------------------------------
# Session
# ---------------------------------------------------------------------------

CAPABILITIES = {
    "supportsConfigurationDoneRequest": True,
    "supportsEvaluateForHovers": True,
    "supportsSetVariable": False,
    "supportsTerminateRequest": True,
    "exceptionBreakpointFilters": [
        {"filter": "uncaught", "label": "Uncaught Exceptions", "default": True},
    ],
}


@dataclass
class DapSession:
    """One debug session: request dispatch + events, no transport of its own."""

    outbox: list = field(default_factory=list)        # messages to send
    debugger: Optional[WhisperDebugger] = None
    source: str = ""
    source_path: str = ""
    configured: bool = False
    terminated: bool = False
    _seq: int = 1
    _breakpoints: Dict[int, int] = field(default_factory=dict)  # line -> stmt idx
    _stop_reason: str = ""
    _thread_id: int = 1
    _launch_args: Dict[str, Any] = field(default_factory=dict)
    _started: bool = False

    # -- helpers -------------------------------------------------------------
    def _next_seq(self) -> int:
        seq = self._seq
        self._seq += 1
        return seq

    def _respond(self, request: Dict[str, Any], *, success: bool,
                 body: Optional[Dict[str, Any]] = None,
                 message: Optional[str] = None) -> Dict[str, Any]:
        response = {
            "seq": self._next_seq(),
            "type": "response",
            "request_seq": request.get("seq", 0),
            "success": success,
            "command": request.get("command", ""),
        }
        if message:
            response["message"] = message
        if body is not None:
            response["body"] = body
        self.outbox.append(response)
        return response

    def _event(self, event: str, body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        message = {"seq": self._next_seq(), "type": "event", "event": event}
        if body is not None:
            message["body"] = body
        self.outbox.append(message)
        return message

    def drain(self) -> List[Dict[str, Any]]:
        messages, self.outbox = self.outbox, []
        return messages

    # -- dispatch ---------------------------------------------------------------
    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process one DAP request; returns the response (events queue in outbox)."""
        if not isinstance(request, dict) or request.get("type") != "request":
            raise DapProtocolError("handle() expects a DAP request object")
        command = str(request.get("command") or "")
        handler: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = getattr(
            self, f"on_{command}", None)
        if handler is None:
            return self._respond(request, success=False,
                                 message=f"unsupported request {command!r}")
        if self.terminated and command not in ("disconnect", "terminate"):
            return self._respond(request, success=False,
                                 message="session already terminated")
        try:
            return handler(request)
        except DapProtocolError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad request must not kill the adapter
            return self._respond(request, success=False,
                                 message=f"{type(exc).__name__}: {exc}")

    # -- lifecycle requests --------------------------------------------------------
    def on_initialize(self, request):
        self._respond(request, success=True, body={"supportsCompletionsRequest": False,
                                                   **CAPABILITIES})
        self._event("initialized")
        return self._last_response()

    def _last_response(self):
        for message in reversed(self.outbox):
            if message.get("type") == "response":
                return message
        raise DapProtocolError("no response queued")

    def on_launch(self, request):
        args = request.get("arguments") or {}
        program = args.get("program")
        entry = str(args.get("entry") or "main")
        if not program:
            return self._respond(request, success=False, message="launch requires arguments.program")
        path = Path(str(program))
        if not path.is_file():
            return self._respond(request, success=False,
                                 message=f"program not found: {program}")
        self.source_path = str(path)
        self.source = path.read_text(encoding="utf-8")
        self.debugger = WhisperDebugger(self.source, entry=entry)
        self._launch_args = args
        self._started = False
        for line, stmt in self._breakpoints.items():
            if stmt is not None:
                self.debugger.set_breakpoint(stmt)
        response = self._respond(request, success=True)
        if self.configured:  # client sent launch after configurationDone
            self._start()
        return response

    def _start(self) -> None:
        if self._started or self.debugger is None:
            return
        self._started = True
        self._run_and_report(stop_on_entry=bool(self._launch_args.get("stopOnEntry")))

    def on_configurationDone(self, request):
        self.configured = True
        response = self._respond(request, success=True)
        self._start()
        return response

    def on_attach(self, request):
        return self._respond(request, success=False, message="attach is not supported")

    def on_disconnect(self, request):
        self.terminated = True
        response = self._respond(request, success=True)
        self._event("terminated")
        return response

    def on_terminate(self, request):
        self.terminated = True
        response = self._respond(request, success=True)
        self._event("terminated")
        return response

    # -- breakpoints -----------------------------------------------------------------
    def on_setBreakpoints(self, request):
        args = request.get("arguments") or {}
        source = args.get("source") or {}
        path = str(source.get("path") or self.source_path or "")
        requested = args.get("breakpoints") or []
        if self.source_path and path and Path(path) != Path(self.source_path):
            return self._respond(request, success=False,
                                 message="breakpoints for another source are not supported")
        self._breakpoints.clear()
        verified = []
        for index, bp in enumerate(requested):
            line = int((bp or {}).get("line", 0))
            stmt = line_to_stmt_index(self.source, line) if self.source else None
            self._breakpoints[line] = stmt  # type: ignore[assignment]
            entry = {"id": index + 1, "verified": stmt is not None, "line": line}
            if stmt is None:
                entry["message"] = "no executable statement on this line"
            verified.append(entry)
        if self.debugger is not None:
            self.debugger.breakpoints.clear()
            for stmt in self._breakpoints.values():
                if stmt is not None:
                    self.debugger.set_breakpoint(int(stmt))
        return self._respond(request, success=True, body={"breakpoints": verified})

    def on_setExceptionBreakpoints(self, request):
        filters = (request.get("arguments") or {}).get("filters") or []
        unknown = [f for f in filters if f not in {"uncaught"}]
        if unknown:
            return self._respond(request, success=False,
                                 message=f"unknown exception filters {unknown}")
        return self._respond(request, success=True, body={"breakpoints": [
            {"verified": True, "id": i + 1} for i in range(len(filters))]})

    # -- execution control --------------------------------------------------------------
    def _require_debugger(self):
        if self.debugger is None:
            raise DapProtocolError("no debuggee: call launch first")
        return self.debugger

    def _run_and_report(self, *, stop_on_entry: bool = False) -> None:
        debugger = self._require_debugger()
        if stop_on_entry:
            # Mirror launch()'s initialization, then hold before stmt 0.
            debugger.stack = [debugger.entry]
            debugger.pause()
            self._stop_reason = "entry"
            self._event("stopped", {"reason": "entry", "threadId": self._thread_id,
                                    "allThreadsStopped": True})
            return
        debugger.launch()
        if debugger.finished:
            self._finish()
        else:
            self._stop_reason = "breakpoint"
            self._event("stopped", {"reason": "breakpoint", "threadId": self._thread_id,
                                    "allThreadsStopped": True})

    def _finish(self) -> None:
        self._event("output", {"category": "console", "output": "program finished\n"})
        self._event("exited", {"exitCode": 0})
        self._event("terminated")
        self.terminated = True

    def _resume(self) -> None:
        """continue_exec, but the breakpoint we stopped on fires once only."""
        debugger = self._require_debugger()
        current_ip = getattr(debugger, "ip", None)
        saved = set(debugger.breakpoints)
        if current_ip is not None:
            debugger.breakpoints.discard(current_ip)
        try:
            debugger.continue_exec()
        finally:
            debugger.breakpoints = saved

    def on_continue(self, request):
        debugger = self._require_debugger()
        self._resume()
        response = self._respond(request, success=True, body={"allThreadsContinued": True})
        if debugger.finished:
            self._finish()
        else:
            self._stop_reason = "breakpoint"
            self._event("stopped", {"reason": "breakpoint", "threadId": self._thread_id,
                                    "allThreadsStopped": True})
        return response

    def on_next(self, request):
        debugger = self._require_debugger()
        debugger.step_over()
        response = self._respond(request, success=True)
        if debugger.finished:
            self._finish()
        else:
            self._stop_reason = "step"
            self._event("stopped", {"reason": "step", "threadId": self._thread_id,
                                    "allThreadsStopped": True})
        return response

    def on_stepIn(self, request):
        return self.on_next(request)

    def on_stepOut(self, request):
        return self.on_next(request)

    def on_pause(self, request):
        debugger = self._require_debugger()
        debugger.pause()
        response = self._respond(request, success=True)
        self._stop_reason = "pause"
        self._event("stopped", {"reason": "pause", "threadId": self._thread_id,
                                "allThreadsStopped": True})
        return response

    # -- inspection ----------------------------------------------------------------------
    def on_threads(self, request):
        if self.debugger is None:
            return self._respond(request, success=False, message="no debuggee")
        return self._respond(request, success=True, body={"threads": [
            {"id": self._thread_id, "name": "whisper-main"}]})

    def _frames(self) -> List[Dict[str, Any]]:
        debugger = self._require_debugger()
        stack = debugger.call_stack()
        frames = []
        for index, name in enumerate(reversed(stack)):
            frames.append({"id": index + 1, "name": name,
                           "line": 1, "column": 1, "source": {
                               "name": Path(self.source_path).name or "debuggee.wh",
                               "path": self.source_path}})
        return frames

    def on_stackTrace(self, request):
        frames = self._frames()
        return self._respond(request, success=True, body={
            "stackFrames": frames, "totalFrames": len(frames)})

    def on_scopes(self, request):
        self._require_debugger()
        frame_id = int((request.get("arguments") or {}).get("frameId", 0))
        if frame_id < 1 or frame_id > len(self._frames()):
            return self._respond(request, success=False,
                                 message=f"unknown frameId {frame_id}")
        return self._respond(request, success=True, body={"scopes": [
            {"name": "Locals", "variablesReference": 1, "expensive": False}]})

    def on_variables(self, request):
        debugger = self._require_debugger()
        ref = int((request.get("arguments") or {}).get("variablesReference", 0))
        if ref != 1:
            return self._respond(request, success=False,
                                 message=f"unknown variablesReference {ref}")
        variables = []
        for name, value in sorted(debugger.inspect_locals().items()):
            entry = {"name": name, "value": repr(value), "type": type(value).__name__,
                     "variablesReference": 0}
            variables.append(entry)
        return self._respond(request, success=True, body={"variables": variables})

    def on_evaluate(self, request):
        debugger = self._require_debugger()
        args = request.get("arguments") or {}
        expression = str(args.get("expression") or "").strip()
        if not expression:
            return self._respond(request, success=False, message="empty expression")
        try:
            value = debugger.interp.eval_expr(expression, dict(debugger.locals))
        except Exception as exc:  # noqa: BLE001 - report evaluation errors to the client
            return self._respond(request, success=False,
                                 message=f"evaluate failed: {type(exc).__name__}: {exc}")
        return self._respond(request, success=True, body={
            "result": repr(value), "type": type(value).__name__,
            "variablesReference": 0})

    def on_source(self, request):
        return self._respond(request, success=False, message="source request not supported")

    def on_setVariable(self, request):
        return self._respond(request, success=False, message="setVariable not supported")

    # -- info ---------------------------------------------------------------------------
    def stopped_reason(self) -> str:
        return self._stop_reason

    def breakpoint_map(self) -> Dict[int, int]:
        return dict(self._breakpoints)


# ---------------------------------------------------------------------------
# Server loop
# ---------------------------------------------------------------------------

def serve(reader, writer) -> int:
    """Run DAP over a stream pair until EOF/disconnect. Returns exit code."""
    wire = DapWire(reader, writer)
    session = DapSession()
    while True:
        try:
            request = wire.read()
        except DapProtocolError as exc:
            wire.send({"seq": 0, "type": "event", "event": "output",
                       "body": {"category": "stderr", "output": f"adapter error: {exc}\n"}})
            return 2
        if request is None:
            return 0
        if request.get("type") != "request":
            wire.send({"seq": 0, "type": "event", "event": "output",
                       "body": {"category": "stderr",
                                "output": "ignoring non-request DAP message\n"}})
            continue
        session.handle(request)
        for message in session.drain():
            wire.send(message)
        if session.terminated and request.get("command") in ("disconnect", "terminate"):
            return 0


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(
        prog="wh-dap", description="Debug Adapter Protocol server for Whisper Lang")
    parser.add_argument("--stdio", action="store_true", default=True,
                        help="serve DAP over stdin/stdout (default)")
    parser.parse_args(argv)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    return serve(stdin, stdout)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "TOKEN", "DapProtocolError", "DapWire", "DapSession", "LaunchConfig",
    "CAPABILITIES", "executable_lines", "line_to_stmt_index", "serve", "main",
]
