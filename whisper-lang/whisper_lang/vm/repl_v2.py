"""WHISP-601: multi-line full-language `whisper repl` v2.

``ReplSession.feed(line)`` consumes one input line at a time and
returns the output lines for it (empty while a multi-line buffer is
still incomplete). Continuation is detected for unbalanced brackets,
unterminated strings, trailing operators, and indented block bodies
(``fn``/``if``/``for``/... — a dedented or blank line closes the
block). Execution runs through the full-language runtime with the
session environment carried across inputs (injected runtime names
filtered out), so functions defined in one input are callable in the
next. Commands: ``:vars``, ``:type <expr>``, ``:load <path>``,
``:reset``, ``:history``, ``:help``, ``:quit``.
"""
from __future__ import annotations

import sys
from pathlib import Path

_BLOCK_STARTERS = ("fn ", "if ", "elif ", "else", "while ", "for ",
                   "match ", "struct ", "enum ", "type ", "impl ")
_TRAILING_OPS = ("+", "-", "*", "/", "%", "**", "==", "!=", "<=", ">=",
                 "<", ">", "and", "or", "|>", "??", ",", "=", ":")
_INJECTED = {"Err", "Ok", "Some", "WhisperList", "ask", "input", "json",
             "json_dumps", "json_loads", "py_try"}
HELP_TEXT = """commands:
  :vars            list session variables
  :type <expr>     show the type of a variable or expression
  :load <path>     load and run a .wh file in this session
  :reset           clear all session variables
  :history         show past inputs
  :help            this text
  :quit / :exit    leave the repl"""


class ReplQuit(Exception):
    pass


def _type_name(value) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "Bool"
    if isinstance(value, int):
        return "Int"
    if isinstance(value, float):
        return "Float"
    if isinstance(value, str):
        return "Str"
    if isinstance(value, (list, tuple)):
        return "List"
    if isinstance(value, dict):
        return "Map"
    if callable(value):
        return "function"
    return type(value).__name__


def _ends_with_operator(line: str) -> bool:
    """True when ``line`` is a flat continuation waiting for its right operand."""
    if line[-1:] in "+-*/%=,":
        return True
    for op in _TRAILING_OPS:
        if len(op) <= 1:
            continue
        if op.isalpha():
            # Word operators only count as tokens, so `factor` is complete.
            if line == op or line.endswith(" " + op) or line.endswith("(" + op):
                return True
        elif line.endswith(op):
            return True
    return False


def _brackets_unbalanced(text: str) -> bool:
    depth = {"(": 0, "[": 0, "{": 0}
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str, quote = False, ""
    i = 0
    while i < len(text):
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                in_str = False
        elif ch in ("\"", "'"):
            in_str, quote = True, ch
        elif ch in depth:
            depth[ch] += 1
        elif ch in pairs:
            depth[pairs[ch]] -= 1
            if depth[pairs[ch]] < 0:
                return False  # extra closer: let the parser complain
        i += 1
    if in_str:
        return True
    return any(v > 0 for v in depth.values())


class ReplSession:
    def __init__(self, env: dict | None = None):
        self.env: dict = dict(env or {})
        self.history: list[str] = []
        self._buffer: list[str] = []

    # -- prompts / completeness -------------------------------------------------------
    def prompt(self) -> str:
        return ".. " if self._buffer else ">> "

    @property
    def pending(self) -> bool:
        return bool(self._buffer)

    def _is_block_buffer(self) -> bool:
        for line in self._buffer:
            stripped = line.strip()
            if stripped:
                return stripped.startswith(_BLOCK_STARTERS)
        return False

    def _complete(self) -> bool:
        text = "\n".join(self._buffer)
        nonblank = [line for line in self._buffer if line.strip()]
        if not nonblank:
            return False
        if _brackets_unbalanced(text):
            return False
        last = nonblank[-1].strip()
        if _ends_with_operator(last):
            return False
        if self._is_block_buffer():
            has_indented = any(line[:1] in (" ", "\t") for line in self._buffer)
            return has_indented and self._buffer[-1].strip() == "" \
                if len(self._buffer) > 1 else False
        return True

    # -- execution ----------------------------------------------------------------------
    def _merge(self, globals_dict: dict) -> None:
        for key, value in globals_dict.items():
            if key.startswith("_") or key in _INJECTED:
                continue
            self.env[key] = value

    def _run(self, source: str) -> list[str]:
        from whisper_lang.vm.full_runtime import run_whisper_program
        _ret, printed, globals_dict = run_whisper_program(
            source, extra_env=dict(self.env), call_main=False,
            capture_stdout=True)
        self._merge(globals_dict)
        return list(printed)

    def _evaluate(self, expr: str):
        """Evaluate an expression in the session env (calls included)."""
        # The subset interpreter parses `f(x)` as the bare name `f` and would
        # echo the function object, so calls always go through the runtime.
        if "(" not in expr:
            from whisper_lang.cli.main import _eval, _parse_expr
            try:
                return _eval(_parse_expr(expr), dict(self.env), 1)
            except Exception:
                pass
        from whisper_lang.vm.full_runtime import run_whisper_program
        _ret, _printed, globals_dict = run_whisper_program(
            f"let __repl_echo = ({expr})\n",
            extra_env=dict(self.env), call_main=False, capture_stdout=True)
        if "__repl_echo" not in globals_dict:
            raise ValueError(f"could not evaluate {expr!r}")
        return globals_dict["__repl_echo"]

    def _execute(self, source: str) -> list[str]:
        self.history.append(source)
        stripped = source.strip()
        # Bare-expression echo for single-line buffers.
        if "\n" not in stripped and stripped and not stripped.startswith(
                ("let ", "var ", "print", "assert", "return", "exit")) \
                and "=" not in stripped.split("(")[0].split()[-1] \
                and not any(stripped.startswith(s) for s in _BLOCK_STARTERS):
            try:
                value = self._evaluate(stripped)
                return [repr(value)]
            except Exception:
                pass  # fall through to statement execution for the error
        try:
            return self._run(source)
        except Exception as exc:  # noqa: BLE001 - repl reports, never crashes
            return [f"Error: {type(exc).__name__}: {exc}"]

    def flush(self) -> list[str]:
        if not self._buffer:
            return []
        if self._is_block_buffer():
            source = "\n".join(self._buffer)
        else:
            # Flat continuations (brackets / trailing operators) are one
            # logical line: join with spaces, not newlines.
            source = " ".join(line.strip() for line in self._buffer)
        self._buffer = []
        return self._execute(source)

    # -- commands -------------------------------------------------------------------------
    def _command(self, command: str, arg: str) -> list[str]:
        if command in (":quit", ":exit", ":q"):
            raise ReplQuit
        if command == ":help":
            return HELP_TEXT.splitlines()
        if command == ":vars":
            if not self.env:
                return ["(no variables)"]
            return [f"{name}: {_type_name(value)} = {value!r}"
                    for name, value in sorted(self.env.items())]
        if command == ":type":
            if not arg:
                return ["Error: :type needs a variable or expression"]
            try:
                value = self._evaluate(arg)
            except Exception as exc:  # noqa: BLE001
                return [f"Error: {type(exc).__name__}: {exc}"]
            return [f"{arg}: {_type_name(value)} = {value!r}"]
        if command == ":load":
            if not arg:
                return ["Error: :load needs a path"]
            path = Path(arg)
            if not path.is_file():
                return [f"Error: file not found: {arg}"]
            source = path.read_text(encoding="utf-8")
            out = self._execute(source)
            return out + [f"loaded {arg}"]
        if command == ":reset":
            self.env.clear()
            return ["environment reset"]
        if command == ":history":
            if not self.history:
                return ["(empty history)"]
            return [f"{i}: {entry.splitlines()[0]}"
                    for i, entry in enumerate(self.history, 1)]
        return [f"Error: unknown command {command} (try :help)"]

    # -- main entry -----------------------------------------------------------------------
    def feed(self, line: str) -> list[str]:
        """Feed one input line; returns output lines ([] while incomplete)."""
        stripped = line.strip()
        if not self._buffer and stripped.startswith(":"):
            parts = stripped.split(None, 1)
            return self._command(parts[0], parts[1] if len(parts) > 1 else "")
        if self._is_block_buffer() and self._buffer:
            indented = line[:1] in (" ", "\t")
            if stripped and not indented:
                out = self.flush()
                fresh = self.feed(line)
                return out + fresh
            if not stripped:
                return self.flush()
        self._buffer.append(line)
        if self._complete():
            return self.flush()
        return []


def run_repl(instream=None, outstream=None) -> int:
    source = sys.stdin if instream is None else instream
    out = sys.stdout if outstream is None else outstream
    session = ReplSession()
    while True:
        out.write(session.prompt())
        out.flush()
        line = source.readline()
        if line == "":
            for text in session.flush():
                out.write(text + "\n")
            break
        try:
            outputs = session.feed(line.rstrip("\n"))
        except ReplQuit:
            break
        for text in outputs:
            out.write(text + "\n")
        out.flush()
    return 0


def main() -> int:
    return run_repl()


__all__ = [
    "ReplSession", "ReplQuit", "HELP_TEXT", "run_repl", "main",
]
