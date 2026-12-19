"""Interactive Whisper REPL (`whisper repl`) preserving variables, functions, and :type/:ast/:quit."""

from __future__ import annotations

import re
from typing import Any, Dict

from whisper_lang.frontend.lexer import tokenize


class WhisperREPL:
    """Persistent interactive REPL for Whisper (.wh)."""

    def __init__(self) -> None:
        self.env: Dict[str, Any] = {}
        self.running = True

    def _infer_type(self, val: Any) -> str:
        if isinstance(val, bool):
            return "bool"
        if isinstance(val, int):
            return "i64"
        if isinstance(val, float):
            return "f64"
        if isinstance(val, str):
            return "str"
        if callable(val):
            return "fn"
        return type(val).__name__

    def eval_line(self, line: str) -> str:
        s = line.strip()
        if not s:
            return ""
        if s in (":quit", ":exit"):
            self.running = False
            return "bye"
        if s.startswith(":type "):
            expr = s[6:].strip()
            val = eval(expr, {"__builtins__": {}}, self.env)
            return self._infer_type(val)
        if s.startswith(":ast "):
            expr = s[5:].strip()
            toks = tokenize(expr)
            return repr([(t.kind, t.lexeme) for t in toks if t.kind != "EOF"])

        m_decl = re.match(r"^(?:let(?:\s+mut)?|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", s)
        if m_decl:
            name, expr = m_decl.group(1), m_decl.group(2)
            val = eval(expr, {"__builtins__": {}}, self.env)
            self.env[name] = val
            return repr(val)

        val = eval(s, {"__builtins__": {}}, self.env)
        return repr(val)
