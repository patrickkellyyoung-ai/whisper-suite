"""Cooperative IDE controls for the standalone WhisperDebugger.

Pause/stop take effect between statements, not inside a blocking Python interop
call. Only the debugger's current scalar statement subset is exposed; compiler
and expression execution remain entirely in the standalone toolchain.
"""
from __future__ import annotations

import math
import threading
import uuid

from whisper_lang.frontend.parser import ReturnStmt
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt
from whisper_lang.tools.debugger import WhisperDebugger


def _safe(value):
    if value is None or type(value) in (bool, int, str):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"type": "float", "repr": repr(value)}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    return {"type": type(value).__name__, "repr": repr(value)[:2000]}


class DebugSession:
    def __init__(self, source: str, entry: str, breakpoints: list[int]):
        self.id = uuid.uuid4().hex
        self.debugger = WhisperDebugger(source, entry)
        function = self.debugger.interp.functions.get(entry)
        if function is None or function.params:
            raise ValueError("debugger requires an existing zero-argument entry function")
        if any(not isinstance(stmt, (VarDeclStmt, AssignStmt, ReturnStmt))
               or (isinstance(stmt, AssignStmt) and stmt.op not in ("=", "+=", "-="))
               for stmt in function.body):
            raise ValueError("program uses statements outside the standalone debugger subset")
        if any(type(index) is not int or not 0 <= index < len(function.body) for index in breakpoints):
            raise ValueError("breakpoints must be valid zero-based statement indices")
        for index in breakpoints:
            self.debugger.set_breakpoint(index)
        self.debugger.stack = [entry]
        self._condition = threading.Condition()
        self._state = "running"
        self._running = True
        self._stop = False
        self._skip_breakpoint = False
        self._single_step = False
        self._error = None
        self._thread = threading.Thread(target=self._run, name=f"whisper-debug-{self.id}", daemon=True)

    def start(self):
        self._thread.start()

    def snapshot(self):
        with self._condition:
            return {"session": self.id, "state": self._state, "ip": self.debugger.ip,
                    "locals": _safe(self.debugger.inspect_locals()),
                    "stack": self.debugger.call_stack(),
                    "return_value": _safe(self.debugger.return_value), "error": self._error}

    def command(self, action: str):
        with self._condition:
            if action == "status":
                return self.snapshot()
            if action == "stop":
                if self._state not in ("finished", "failed", "stopped"):
                    self._stop = True
                    self._state = "stopping"
                    self._condition.notify_all()
                return self.snapshot()
            if action == "pause" and self._state == "running":
                self._running = False
                self._state = "pausing"
            elif action in ("continue", "step-over") and self._state == "paused":
                self._running = True
                self._skip_breakpoint = True
                self._single_step = action == "step-over"
                self._state = "running"
            else:
                raise ValueError(f"cannot {action} while debugger is {self._state}")
            self._condition.notify_all()
            return self.snapshot()

    def _run(self):
        while True:
            with self._condition:
                if self._stop:
                    self._state = "stopped"
                    return
                if self.debugger.finished:
                    self._state = "finished"
                    return
                breakpoint = self.debugger.ip in self.debugger.breakpoints and not self._skip_breakpoint
                if not self._running or breakpoint:
                    self._running = False
                    self._state = "paused"
                    self.debugger.paused = True
                    self._condition.wait_for(lambda: self._running or self._stop)
                    continue
                self.debugger.paused = False
                self._skip_breakpoint = False
            try:
                self.debugger.step_over()
            except (ArithmeticError, LookupError, NameError, SyntaxError, TypeError, ValueError, RuntimeError) as exc:
                with self._condition:
                    self._state = "failed"
                    self._error = f"{type(exc).__name__}: {exc}"
                return
            with self._condition:
                if self._single_step:
                    self._running = False
                    self._single_step = False

    def close(self):
        self.command("stop")
        self._thread.join(timeout=5)
        if self._thread.is_alive():
            raise RuntimeError("debugger is still inside a blocking statement; stop not acknowledged")


class DebuggerBridge:
    def __init__(self):
        self._lock = threading.RLock()
        self.session: DebugSession | None = None

    def handle(self, data: dict):
        action = data.get("action")
        if action not in ("start", "pause", "continue", "step-over", "stop", "status"):
            raise ValueError("unknown debugger action")
        with self._lock:
            if action == "start":
                if self.session and self.session.snapshot()["state"] not in ("finished", "failed", "stopped"):
                    raise ValueError("stop the active debug session before starting another")
                source, entry, breakpoints = data.get("source"), data.get("entry", "main"), data.get("breakpoints", [])
                if (not isinstance(source, str) or not isinstance(entry, str) or not entry
                        or not isinstance(breakpoints, list)):
                    raise ValueError("source, entry and breakpoint list required")
                session = DebugSession(source, entry, breakpoints)
                if self.session:
                    self.session.close()
                self.session = session
                session.start()
                return session.snapshot()
            if self.session is None:
                if action == "status":
                    return {"session": None, "state": "idle", "locals": {}, "stack": [], "error": None}
                raise ValueError("no debug session is active")
            if data.get("session") != self.session.id:
                raise ValueError("debug session ID is missing or stale")
            return self.session.command(action)

    def close(self):
        with self._lock:
            if self.session:
                self.session.close()
