"""WHISP-108: Standalone CLI debugger (breakpoints, step, inspect)."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from whisper_lang.frontend.parser import ReturnStmt, parse_program
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt
from whisper_lang.vm.interpreter import WhisperInterpreter


class WhisperDebugger:
    """IDE-independent standalone debugger for Whisper programs."""

    def __init__(self, source: str, entry: str = "main") -> None:
        self.module = parse_program(source)
        self.interp = WhisperInterpreter(self.module)
        self.entry = entry
        self.breakpoints: Set[int] = set()
        self.locals: Dict[str, Any] = {}
        self.stack: List[str] = []
        self.ip: int = 0
        self.paused: bool = False
        self.finished: bool = False
        self.return_value: Any = None

    def set_breakpoint(self, stmt_index: int) -> None:
        self.breakpoints.add(stmt_index)

    def launch(self) -> None:
        self.stack = [self.entry]
        self.ip = 0
        self.paused = False
        self.finished = False
        self._run_until_stop()

    def pause(self) -> None:
        self.paused = True

    def step_over(self) -> None:
        if self.finished:
            return
        self._exec_one()

    def continue_exec(self) -> None:
        self.paused = False
        self._run_until_stop()

    def inspect_locals(self) -> Dict[str, Any]:
        return dict(self.locals)

    def call_stack(self) -> List[str]:
        return list(self.stack)

    def _exec_one(self) -> None:
        fn = self.interp.functions[self.entry]
        if self.ip >= len(fn.body):
            self.finished = True
            self.stack.clear()
            return
        stmt = fn.body[self.ip]
        self.ip += 1
        if isinstance(stmt, VarDeclStmt):
            self.locals[stmt.name] = self.interp.eval_expr(stmt.value_expr, self.locals)
        elif isinstance(stmt, AssignStmt):
            val = self.interp.eval_expr(stmt.value_expr, self.locals)
            if stmt.op == "=":
                self.locals[stmt.target] = val
            elif stmt.op == "+=":
                self.locals[stmt.target] += val
            elif stmt.op == "-=":
                self.locals[stmt.target] -= val
        elif isinstance(stmt, ReturnStmt):
            self.return_value = self.interp.eval_expr(stmt.expr, self.locals)
            self.finished = True
            self.stack.clear()

    def _run_until_stop(self) -> None:
        while not self.finished and not self.paused:
            if self.ip in self.breakpoints:
                self.paused = True
                break
            self._exec_one()
