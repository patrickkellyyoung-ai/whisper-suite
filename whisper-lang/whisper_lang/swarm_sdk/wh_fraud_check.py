"""AST anti-stub & anti-``assert(true)`` fraud detector for ``.wh`` files (WHISP2-087).

Whisper Lang v2.0 Pillar 3: swarm tooling. Scans `.wh` sources for the classic
ticket-farm fraud patterns before a receipt is trusted:

  * empty / stub function bodies (`pass`, `...`),
  * functions that only `return` a constant literal (`return 0`, `return none`,
    `return true`, `return "..."`, `return []` ...),
  * functions that only print a constant (especially a fake `*_OK` token),
  * tautological assertions: `assert(true)`, `assert(1 == 1)`, `assert(x == x)`,
    `assert(not false)`, constant-folded truthy conditions, always-false asserts,
  * `if true:` / `elif x == x:` constant conditions,
  * `test_*` functions with no assertions,
  * duplicated `test_*` bodies copy-pasted across functions,
  * TODO/FIXME/stub markers in comments and not-implemented panics,
  * no-op expression statements (bare literals / identifiers with no effect).

It is a real indentation-aware analyzer: it tokenizes the source itself (strings,
numbers, comments `#` and `//`, multi-line bracket continuations), builds
logical lines and function blocks, and evaluates assertion/condition expressions
with a small constant-folding expression evaluator (literals, `not/and/or`,
comparisons, arithmetic, `x == x` self-comparisons).

Public API:
    analyze_source(source, path="<memory>") -> FraudReport
    analyze_file(path) -> FraudReport
    format_report(report) -> str
    main(argv=None) -> int    # no args => run bundled tests; files => scan

Exit code of the CLI is 1 when any error-severity finding exists (or any
finding at all with ``--strict``).
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

PASS_TOKEN = "WHISP2_087_OK"

_MULTI_OPS = (
    "...", "->", "=>", "==", "!=", "<=", ">=", "+=", "-=", "*=", "/=", "**",
    "&&", "||", "::", "..", "?.", "??",
)
_LITERAL_WORDS = frozenset({"true", "false", "none", "null"})
_STMT_KEYWORDS = frozenset({
    "let", "var", "const", "return", "if", "elif", "else", "while", "for",
    "match", "break", "continue", "import", "from", "fn", "fun", "func",
    "struct", "enum", "impl", "trait", "type", "pub", "pass", "async", "await",
    "pyimport", "export", "extern",
})
_PRINT_NAMES = frozenset({"print", "println", "echo", "puts", "eprintln", "log"})
_STUB_MARKER_RE = re.compile(
    r"\b(TODO|FIXME|XXX|PLACEHOLDER|STUB|NOT\s+IMPLEMENTED|HACK)\b", re.IGNORECASE)
_PASS_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9_]*_OK\b")
_NOT_IMPL_CALL_RE = re.compile(r"\b(not\s+implemented|todo|stub|placeholder)\b", re.IGNORECASE)


class FraudCheckError(ValueError):
    """Raised when the source cannot be tokenized/analyzed."""


# ---- tokenizer ---------------------------------------------------------------

@dataclass(frozen=True)
class Tok:
    kind: str          # IDENT | NUMBER | STRING | OP
    text: str
    line: int
    col: int


@dataclass
class LogicalLine:
    indent: int
    line: int
    tokens: list[Tok]

    @property
    def texts(self) -> list[str]:
        return [t.text for t in self.tokens]


def _scan(source: str) -> tuple[list[LogicalLine], list[tuple[int, str]]]:
    """Tokenize .wh source into logical lines (brackets join continuation lines)."""
    if not isinstance(source, str):
        raise FraudCheckError("source must be a string")
    src = source.replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = src.split("\n")
    logical: list[LogicalLine] = []
    comments: list[tuple[int, str]] = []
    cur: LogicalLine | None = None
    depth = 0

    for lineno, raw in enumerate(raw_lines, 1):
        i = 0
        if cur is None:
            indent = 0
            j = 0
            while j < len(raw) and raw[j] in " \t":
                if raw[j] == "\t":
                    raise FraudCheckError(f"tab indentation is not allowed (line {lineno})")
                indent += 1
                j += 1
            i = j
            if i >= len(raw):
                continue
            if raw.startswith("#", i) or raw.startswith("//", i):
                comments.append((lineno, raw[i:]))
                continue
            cur = LogicalLine(indent, lineno, [])

        while i < len(raw):
            ch = raw[i]
            if ch in " \t":
                i += 1
                continue
            if ch == "#" or raw.startswith("//", i):
                comments.append((lineno, raw[i:]))
                break
            if ch in "\"'":
                quote = ch
                j = i + 1
                buf = [ch]
                while j < len(raw):
                    c = raw[j]
                    buf.append(c)
                    if c == "\\" and j + 1 < len(raw):
                        buf.append(raw[j + 1])
                        j += 2
                        continue
                    j += 1
                    if c == quote:
                        break
                else:
                    raise FraudCheckError(f"unterminated string literal (line {lineno})")
                cur.tokens.append(Tok("STRING", "".join(buf), lineno, i))
                i = j
                continue
            if ch.isdigit():
                j = i + 1
                if raw.startswith(("0x", "0X"), i):
                    j = i + 2
                    while j < len(raw) and raw[j] in "0123456789abcdefABCDEF":
                        j += 1
                else:
                    while j < len(raw) and raw[j].isdigit():
                        j += 1
                    if j + 1 < len(raw) and raw[j] == "." and raw[j + 1].isdigit():
                        j += 1
                        while j < len(raw) and raw[j].isdigit():
                            j += 1
                    if j < len(raw) and raw[j] in "eE":
                        k = j + 1
                        if k < len(raw) and raw[k] in "+-":
                            k += 1
                        if k < len(raw) and raw[k].isdigit():
                            j = k
                            while j < len(raw) and raw[j].isdigit():
                                j += 1
                cur.tokens.append(Tok("NUMBER", raw[i:j], lineno, i))
                i = j
                continue
            if ch.isalpha() or ch == "_":
                j = i + 1
                while j < len(raw) and (raw[j].isalnum() or raw[j] == "_"):
                    j += 1
                cur.tokens.append(Tok("IDENT", raw[i:j], lineno, i))
                i = j
                continue
            matched = ""
            for op in _MULTI_OPS:
                if raw.startswith(op, i):
                    matched = op
                    break
            if matched:
                cur.tokens.append(Tok("OP", matched, lineno, i))
                if matched in ("(", "[", "{"):
                    depth += 1
                elif matched in (")", "]", "}"):
                    depth -= 1
                    if depth < 0:
                        raise FraudCheckError(f"unmatched closing bracket (line {lineno})")
                i += len(matched)
                continue
            if ch in "([{":
                depth += 1
            elif ch in ")]}":
                depth -= 1
                if depth < 0:
                    raise FraudCheckError(f"unmatched closing bracket (line {lineno})")
            cur.tokens.append(Tok("OP", ch, lineno, i))
            i += 1

        if depth <= 0:
            if cur is not None and cur.tokens:
                logical.append(cur)
            cur = None

    if depth > 0:
        raise FraudCheckError("unclosed bracket at end of file")
    if cur is not None and cur.tokens:
        logical.append(cur)
    return logical, comments


# ---- constant folding expression evaluator -----------------------------------

_UNKNOWN = object()


@dataclass
class _Eval:
    value: Any
    toks: list[str]
    self_compare: bool = False

    @property
    def constant(self) -> bool:
        return self.value is not _UNKNOWN


class _Abort(Exception):
    pass


class _ExprParser:
    def __init__(self, tokens: Sequence[Tok]) -> None:
        self.toks = list(tokens)
        self.i = 0

    def peek(self, offset: int = 0) -> Optional[Tok]:
        j = self.i + offset
        return self.toks[j] if 0 <= j < len(self.toks) else None

    def take(self) -> Tok:
        tok = self.peek()
        if tok is None:
            raise _Abort()
        self.i += 1
        return tok

    def accept(self, text: str) -> Optional[Tok]:
        tok = self.peek()
        if tok is not None and tok.text == text:
            self.i += 1
            return tok
        return None

    def parse(self) -> _Eval:
        ev = self.parse_or()
        if self.i != len(self.toks):
            raise _Abort()
        return ev

    def parse_or(self) -> _Eval:
        left = self.parse_and()
        while (tok := self.peek()) is not None and tok.text in ("or", "||"):
            self.take()
            right = self.parse_and()
            toks = left.toks + [tok.text] + right.toks
            sc = left.self_compare or right.self_compare
            if left.constant and bool(left.value):
                left = _Eval(True, toks, sc)
            elif left.constant and not bool(left.value):
                left = _Eval(right.value, toks, sc)
            elif right.constant and bool(right.value):
                left = _Eval(True, toks, sc)
            else:
                left = _Eval(_UNKNOWN, toks, sc)
        return left

    def parse_and(self) -> _Eval:
        left = self.parse_not()
        while (tok := self.peek()) is not None and tok.text in ("and", "&&"):
            self.take()
            right = self.parse_not()
            toks = left.toks + [tok.text] + right.toks
            sc = left.self_compare or right.self_compare
            if left.constant and not bool(left.value):
                left = _Eval(False, toks, sc)
            elif left.constant and bool(left.value):
                left = _Eval(right.value, toks, sc)
            elif right.constant and not bool(right.value):
                left = _Eval(False, toks, sc)
            else:
                left = _Eval(_UNKNOWN, toks, sc)
        return left

    def parse_not(self) -> _Eval:
        tok = self.peek()
        if tok is not None and tok.text in ("not", "!"):
            self.take()
            inner = self.parse_not()
            toks = [tok.text] + inner.toks
            if inner.constant:
                return _Eval(not bool(inner.value), toks, inner.self_compare)
            return _Eval(_UNKNOWN, toks, inner.self_compare)
        return self.parse_comparison()

    def parse_comparison(self) -> _Eval:
        left = self.parse_add()
        while (tok := self.peek()) is not None and tok.text in (
                "==", "!=", "<", "<=", ">", ">="):
            self.take()
            right = self.parse_add()
            toks = left.toks + [tok.text] + right.toks
            sc = left.self_compare or right.self_compare
            op = tok.text
            same_expr = (bool(left.toks) and left.toks == right.toks
                         and "(" not in left.toks
                         and not any(t in _STMT_KEYWORDS - _LITERAL_WORDS
                                     for t in left.toks))
            if same_expr and op in ("==", "<=", ">="):
                left = _Eval(True, toks, True)
                continue
            if same_expr and op in ("!=", "<", ">"):
                left = _Eval(False, toks, True)
                continue
            if left.constant and right.constant:
                try:
                    if op == "==":
                        val = left.value == right.value
                    elif op == "!=":
                        val = left.value != right.value
                    elif op == "<":
                        val = left.value < right.value
                    elif op == "<=":
                        val = left.value <= right.value
                    elif op == ">":
                        val = left.value > right.value
                    else:
                        val = left.value >= right.value
                    left = _Eval(val, toks, sc)
                    continue
                except TypeError:
                    pass
            left = _Eval(_UNKNOWN, toks, sc)
        return left

    def parse_add(self) -> _Eval:
        left = self.parse_mul()
        while (tok := self.peek()) is not None and tok.text in ("+", "-"):
            self.take()
            right = self.parse_mul()
            toks = left.toks + [tok.text] + right.toks
            sc = left.self_compare or right.self_compare
            if left.constant and right.constant:
                try:
                    if tok.text == "+":
                        val = left.value + right.value
                        if isinstance(left.value, str) and isinstance(right.value, str):
                            pass
                    else:
                        val = left.value - right.value
                    left = _Eval(val, toks, sc)
                    continue
                except TypeError:
                    pass
            left = _Eval(_UNKNOWN, toks, sc)
        return left

    def parse_mul(self) -> _Eval:
        left = self.parse_unary()
        while (tok := self.peek()) is not None and tok.text in ("*", "/", "%"):
            self.take()
            right = self.parse_unary()
            toks = left.toks + [tok.text] + right.toks
            sc = left.self_compare or right.self_compare
            if left.constant and right.constant:
                try:
                    a, b = left.value, right.value
                    if tok.text == "*":
                        val = a * b
                    elif tok.text == "/":
                        val = a / b
                    else:
                        val = a % b
                    left = _Eval(val, toks, sc)
                    continue
                except (TypeError, ZeroDivisionError):
                    pass
            left = _Eval(_UNKNOWN, toks, sc)
        return left

    def parse_unary(self) -> _Eval:
        tok = self.peek()
        if tok is not None and tok.text in ("-", "+"):
            self.take()
            inner = self.parse_unary()
            toks = [tok.text] + inner.toks
            if inner.constant and isinstance(inner.value, (int, float)) \
                    and not isinstance(inner.value, bool):
                val = -inner.value if tok.text == "-" else inner.value
                return _Eval(val, toks, inner.self_compare)
            return _Eval(_UNKNOWN, toks, inner.self_compare)
        return self.parse_postfix()

    def _consume_group(self, open_ch: str) -> list[str]:
        close_ch = {"(": ")", "[": "]", "{": "}"}[open_ch]
        if not self.accept(open_ch):
            raise _Abort()
        depth = 1
        out = [open_ch]
        while True:
            tok = self.take()
            out.append(tok.text)
            if tok.text in ("(", "[", "{"):
                depth += 1
            elif tok.text in (")", "]", "}"):
                depth -= 1
                if depth == 0:
                    if tok.text != close_ch:
                        raise _Abort()
                    return out

    def parse_postfix(self) -> _Eval:
        tok = self.peek()
        if tok is None:
            raise _Abort()
        if tok.text == "(":
            self.take()
            inner = self.parse_or()
            close = self.accept(")")
            if close is None:
                raise _Abort()
            ev = _Eval(inner.value, ["("] + inner.toks + [")"], inner.self_compare)
        elif tok.kind == "NUMBER":
            self.take()
            try:
                value: Any = (int(tok.text, 16) if tok.text.lower().startswith("0x")
                              else (float(tok.text) if any(c in tok.text for c in ".eE")
                                    else int(tok.text)))
            except ValueError:
                raise _Abort()
            ev = _Eval(value, [tok.text])
        elif tok.kind == "STRING":
            self.take()
            try:
                value = ast.literal_eval(tok.text)
            except Exception:  # noqa: BLE001
                value = tok.text[1:-1]
            ev = _Eval(value, [tok.text])
        elif tok.kind == "IDENT":
            self.take()
            low = tok.text.lower()
            if low == "true":
                ev = _Eval(True, [tok.text])
            elif low == "false":
                ev = _Eval(False, [tok.text])
            elif low in ("none", "null"):
                ev = _Eval(None, [tok.text])
            else:
                ev = _Eval(_UNKNOWN, [tok.text])
        else:
            raise _Abort()

        # Postfix chains: calls, indexing, member access.
        while True:
            nxt = self.peek()
            if nxt is None:
                break
            if nxt.text == "(":
                grp = self._consume_group("(")
                ev = _Eval(_UNKNOWN, ev.toks + grp, ev.self_compare)
            elif nxt.text == "[":
                grp = self._consume_group("[")
                ev = _Eval(_UNKNOWN, ev.toks + grp, ev.self_compare)
            elif nxt.text in (".", "?."):
                self.take()
                member = self.take()
                ev = _Eval(_UNKNOWN, ev.toks + [nxt.text, member.text], ev.self_compare)
            else:
                break
        return ev


def _eval_expr_tokens(tokens: Sequence[Tok]) -> _Eval:
    """Best-effort constant folding; returns UNKNOWN on anything non-constant."""
    if not tokens:
        return _Eval(None, [])
    try:
        return _ExprParser(tokens).parse()
    except _Abort:
        return _Eval(_UNKNOWN, [t.text for t in tokens])


# ---- token helpers -----------------------------------------------------------

def _match_paren(tokens: Sequence[Tok], open_idx: int) -> int:
    """Index of the ')' matching tokens[open_idx] == '(' (or -1)."""
    depth = 0
    for i in range(open_idx, len(tokens)):
        t = tokens[i].text
        if t in ("(", "[", "{"):
            depth += 1
        elif t in (")", "]", "}"):
            depth -= 1
            if depth == 0:
                return i if t == ")" else -1
    return -1


def _split_top_level(tokens: Sequence[Tok], sep: str = ",") -> list[list[Tok]]:
    args: list[list[Tok]] = []
    cur: list[Tok] = []
    depth = 0
    for tok in tokens:
        if tok.text in ("(", "[", "{"):
            depth += 1
        elif tok.text in (")", "]", "}"):
            depth -= 1
        if tok.text == sep and depth == 0:
            args.append(cur)
            cur = []
        else:
            cur.append(tok)
    args.append(cur)
    return args


@dataclass
class AssertCall:
    line: int
    condition: list[Tok]
    has_parens: bool


def _find_assert_calls(tokens: Sequence[Tok]) -> list[AssertCall]:
    out: list[AssertCall] = []
    i = 0
    n = len(tokens)
    while i < n:
        tok = tokens[i]
        if tok.kind == "IDENT" and tok.text in ("assert", "debug_assert"):
            nxt = tokens[i + 1] if i + 1 < n else None
            if nxt is not None and nxt.text == "(":
                close = _match_paren(tokens, i + 1)
                if close != -1:
                    inner = list(tokens[i + 2:close])
                    parts = _split_top_level(inner, ",")
                    cond = parts[0] if parts else []
                    out.append(AssertCall(tok.line, cond, True))
                    i = close + 1
                    continue
                out.append(AssertCall(tok.line, list(tokens[i + 2:]), False))
                break
            # statement form: `assert true` / `assert x > 0, "msg"`
            rest = list(tokens[i + 1:])
            parts = _split_top_level(rest, ",")
            cond = parts[0] if parts else []
            out.append(AssertCall(tok.line, cond, False))
            break
        i += 1
    return out


def _has_assertion_like(tokens: Sequence[Tok]) -> bool:
    for i, tok in enumerate(tokens):
        if tok.kind != "IDENT":
            continue
        low = tok.text.lower()
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        called = nxt is not None and nxt.text == "("
        if "assert" in low and called:
            return True
        if (low.startswith("expect") or low.startswith("check")
                or low.startswith("require")) and called:
            return True
        if low in ("panic", "fail", "throw", "raise") and called:
            return True
    return False


def _is_call_to(tokens: Sequence[Tok], name: str) -> Optional[list[Tok]]:
    """If the whole line is `name(args)`, return the argument tokens."""
    if len(tokens) >= 3 and tokens[0].kind == "IDENT" and tokens[0].text == name \
            and tokens[1].text == "(" and tokens[-1].text == ")":
        if _match_paren(tokens, 1) == len(tokens) - 1:
            return list(tokens[2:-1])
    return None


def _find_print_literal(tokens: Sequence[Tok]) -> Optional[str]:
    """If the line prints a single constant string, return its inner text."""
    open_idx = None
    for i, tok in enumerate(tokens):
        if tok.text == "(":
            open_idx = i
            break
        if tok.kind == "OP" and tok.text not in (".",):
            return None
    if open_idx is None or tokens[-1].text != ")":
        return None
    name_tokens = [t.text for t in tokens[:open_idx]]
    if not name_tokens:
        return None
    head = name_tokens[-1].lower()
    if head not in _PRINT_NAMES:
        return None
    close = _match_paren(tokens, open_idx)
    if close != len(tokens) - 1:
        return None
    inner = list(tokens[open_idx + 1:close])
    if len(inner) != 1 or inner[0].kind != "STRING":
        return None
    raw = inner[0].text
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        try:
            return str(ast.literal_eval(raw))
        except Exception:  # noqa: BLE001
            return raw[1:-1]
    return raw


def _fn_header(tokens: Sequence[Tok]) -> Optional[str]:
    if not tokens or tokens[-1].text != ":":
        return None
    i = 0
    while i < len(tokens) and tokens[i].text in ("pub", "export", "extern", "async"):
        i += 1
    if i + 2 < len(tokens) and tokens[i].text in ("fn", "fun", "func") \
            and tokens[i + 1].kind == "IDENT" and tokens[i + 2].text == "(":
        return tokens[i + 1].text
    return None


def _is_noop_line(tokens: Sequence[Tok]) -> bool:
    if not tokens:
        return False
    first = tokens[0]
    if first.kind == "IDENT" and first.text in _STMT_KEYWORDS:
        return False
    texts = [t.text for t in tokens]
    if any(t in ("=", "+=", "-=", "*=", "/=", "->", "=>") for t in texts):
        return False
    if any(t in ("(", "[", "{") for t in texts):
        return False
    if ":" in texts or any(t in ("=", "return") for t in texts):
        return False
    # Bare literal or bare identifier (possibly with arithmetic) has no effect.
    has_value = False
    for tok in tokens:
        if tok.kind in ("NUMBER", "STRING"):
            has_value = True
        elif tok.kind == "IDENT":
            if tok.text in _LITERAL_WORDS:
                has_value = True
            elif tok.text in ("and", "or", "not", "in", "is"):
                pass
            else:
                has_value = True
        elif tok.text not in ("+", "-", "*", "/", "%", "**", ".", "==", "!=", "<", "<=", ">", ">=", "&&", "||", "!", '"'):
            return False
    return has_value


# ---- analysis ------------------------------------------------------------------

@dataclass(frozen=True)
class Finding:
    rule: str
    severity: str      # "error" | "warning"
    line: int
    function: Optional[str]
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "severity": self.severity,
            "line": self.line,
            "function": self.function,
            "message": self.message,
        }


@dataclass
class _FunctionBlock:
    name: str
    line: int
    indent: int
    body: list[LogicalLine] = field(default_factory=list)


def _collect_functions(lines: Sequence[LogicalLine]) -> list[_FunctionBlock]:
    funcs: list[_FunctionBlock] = []
    i = 0
    n = len(lines)
    while i < n:
        name = _fn_header(lines[i].tokens)
        if name is None:
            i += 1
            continue
        header = lines[i]
        j = i + 1
        body: list[LogicalLine] = []
        while j < n and lines[j].indent > header.indent:
            body.append(lines[j])
            j += 1
        funcs.append(_FunctionBlock(name, header.line, header.indent, body))
        i = j
    return funcs


def _literal_only(tokens: Sequence[Tok]) -> bool:
    for tok in tokens:
        if tok.kind in ("NUMBER", "STRING"):
            continue
        if tok.kind == "IDENT" and tok.text.lower() in _LITERAL_WORDS:
            continue
        if tok.kind == "OP" and tok.text in ("(", ")", "[", "]", "{", "}", ",", ":", "+", "-", "*", "/", "%", "==", "!=", "<", "<=", ">", ">=", "and", "or", "not"):
            continue
        if tok.kind == "IDENT" and tok.text in ("and", "or", "not"):
            continue
        return False
    return True


def _analyze_function(fn: _FunctionBlock) -> list[Finding]:
    findings: list[Finding] = []

    def add(rule: str, severity: str, line: int, message: str) -> None:
        findings.append(Finding(rule, severity, line, fn.name, message))

    body = fn.body
    if not body:
        add("empty-body", "error", fn.line,
            f"function {fn.name} has an empty body")
        return findings

    nonblank = [ln for ln in body if ln.tokens]
    if nonblank and all(ln.texts in (["..."], ["pass"]) for ln in nonblank):
        add("stub-body", "error", fn.line,
            f"function {fn.name} body is only a stub placeholder")
        return findings

    if len(nonblank) == 1:
        ln = nonblank[0]
        toks = ln.tokens
        texts = ln.texts
        if texts[0] == "return":
            expr = toks[1:]
            if not expr:
                add("trivial-return", "error", ln.line,
                    f"function {fn.name} only returns nothing")
            else:
                ev = _eval_expr_tokens(expr)
                collection = expr[0].text in ("[", "{")
                if (ev.constant or collection) and _literal_only(expr) and "(" not in texts:
                    add("trivial-return", "error", ln.line,
                        f"function {fn.name} only returns constant {''.join(texts[1:])!r}")
        else:
            printed = _find_print_literal(toks)
            if printed is not None:
                if _PASS_TOKEN_RE.search(printed):
                    add("fake-output", "error", ln.line,
                        f"function {fn.name} only prints a pass token {printed!r}")
                else:
                    add("print-only-body", "warning", ln.line,
                        f"function {fn.name} only prints a constant string")

    for ln in body:
        toks = ln.tokens
        if not toks:
            continue
        # -- assertions ---------------------------------------------------
        for call in _find_assert_calls(toks):
            if not call.condition:
                add("assert-empty", "error", call.line,
                    "assertion has no condition")
                continue
            ev = _eval_expr_tokens(call.condition)
            cond_text = "".join(t.text for t in call.condition)
            if ev.constant:
                if ev.self_compare:
                    add("self-comparison", "error", call.line,
                        f"assertion compares identical operands (always constant): {cond_text}")
                elif bool(ev.value):
                    add("assert-true", "error", call.line,
                        f"assertion is a tautology (constant true): {cond_text}")
                else:
                    add("assert-false", "error", call.line,
                        f"assertion condition is constant false: {cond_text}")

        # -- not implemented panics ----------------------------------------
        for i, tok in enumerate(toks):
            if tok.kind != "IDENT":
                continue
            low = tok.text.lower()
            if low in ("unimplemented", "todo", "notimplemented", "notimplementederror"):
                add("not-implemented", "error", ln.line,
                    f"function {fn.name} still contains '{tok.text}'")
                break
            if low in ("panic", "throw", "raise") and i + 2 < len(toks) \
                    and toks[i + 1].text == "(" and toks[i + 2].kind == "STRING":
                arg = _find_print_literal(toks) if toks[0] is tok else None
                raw = toks[i + 2].text.strip("\"'")
                if _NOT_IMPL_CALL_RE.search(raw):
                    add("not-implemented", "error", ln.line,
                        f"function {fn.name} panics with stub message {raw!r}")
                    break

        # -- constant if/elif conditions ------------------------------------
        if toks[0].text in ("if", "elif") and toks[-1].text == ":":
            cond = toks[1:-1]
            if cond:
                ev = _eval_expr_tokens(cond)
                if ev.constant:
                    cond_text = "".join(t.text for t in cond)
                    add("constant-condition", "error", ln.line,
                        f"{toks[0].text} condition is always {'true' if bool(ev.value) else 'false'}: {cond_text}")

        # -- no-op statements -------------------------------------------------
        if _is_noop_line(toks):
            add("noop-statement", "warning", ln.line,
                f"expression statement has no effect: {' '.join(t.text for t in toks)}")

    if fn.name.startswith("test_") or fn.name == "test":
        body_tokens = [t for ln in body for t in ln.tokens]
        if not _has_assertion_like(body_tokens):
            add("test-no-assertions", "error", fn.line,
                f"test function {fn.name} contains no assertions or checks")

    return findings


def _analyze_source_full(source: str, path: str) -> FraudReport:
    lines, comments = _scan(source)
    functions = _collect_functions(lines)
    findings: list[Finding] = []

    # Comment stub markers.
    for lineno, text in comments:
        for match in _STUB_MARKER_RE.finditer(text):
            findings.append(Finding(
                "stub-marker", "warning", lineno, None,
                f"comment contains stub marker '{match.group(1)}'"))

    # Function-level analysis with function attribution.
    def attributed(fn: _FunctionBlock) -> list[Finding]:
        return _analyze_function(fn)

    for fn in functions:
        findings.extend(attributed(fn))

    # Duplicate test bodies across functions.
    seen_bodies: dict[str, _FunctionBlock] = {}
    for fn in functions:
        if not (fn.name.startswith("test_") or fn.name == "test"):
            continue
        norm = " ".join(t.text for ln in fn.body for t in ln.tokens)
        if not norm:
            continue
        if norm in seen_bodies:
            first = seen_bodies[norm]
            findings.append(Finding(
                "duplicate-test-body", "error", fn.line, fn.name,
                f"test function {fn.name} duplicates the body of {first.name} (line {first.line})"))
        else:
            seen_bodies[norm] = fn

    findings.sort(key=lambda f: (f.line, f.severity != "error", f.rule))
    statements = len(lines)
    return FraudReport(
        path=path,
        lines=len(source.replace("\r\n", "\n").replace("\r", "\n").split("\n")),
        functions_checked=len(functions),
        statements_checked=statements,
        findings=findings,
    )


@dataclass
class FraudReport:
    path: str
    lines: int
    functions_checked: int
    statements_checked: int
    findings: list[Finding] = field(default_factory=list)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def is_fraud(self) -> bool:
        return bool(self.errors)

    @property
    def is_clean(self) -> bool:
        return not self.findings

    def rules(self) -> list[str]:
        return [f.rule for f in self.findings]

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "lines": self.lines,
            "functions_checked": self.functions_checked,
            "statements_checked": self.statements_checked,
            "is_fraud": self.is_fraud,
            "is_clean": self.is_clean,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [f.as_dict() for f in self.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def analyze_source(source: str, path: str = "<memory>") -> FraudReport:
    """Analyze `.wh` source text and return a FraudReport."""
    return _analyze_source_full(source, path)


def analyze_file(path: str | Path) -> FraudReport:
    """Read a `.wh` file from disk and analyze it."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise FraudCheckError(f"cannot read {p}: {exc}") from exc
    return analyze_source(text, str(p))


def format_report(report: FraudReport) -> str:
    """Human-readable multi-line report."""
    out = [f"{report.path}: {report.functions_checked} function(s), "
           f"{len(report.errors)} error(s), {len(report.warnings)} warning(s)"]
    if not report.findings:
        out.append("  clean: no fraud patterns detected")
    for f in report.findings:
        fn = f" [{f.function}]" if f.function else ""
        out.append(f"  {report.path}:{f.line}: {f.severity.upper()} {f.rule}{fn}: {f.message}")
    return "\n".join(out)


# ---- CLI -----------------------------------------------------------------------

def _run_self_tests() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[2] / "tests"
    suite = unittest.defaultTestLoader.discover(
        str(tests), pattern="test_whisp2_087_wh_fraud.py")
    if suite.countTestCases() == 0:
        print("no fraud-check tests discovered", file=sys.stderr)
        return 1
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    print(PASS_TOKEN + ": AST anti-stub & anti-assert(true) fraud detector verified")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return _run_self_tests()
    parser = argparse.ArgumentParser(
        prog="wh_fraud_check",
        description="AST anti-stub and anti-assert(true) fraud detector for .wh files")
    parser.add_argument("files", nargs="*", help=".wh files to scan")
    parser.add_argument("--json", action="store_true", help="emit JSON report")
    parser.add_argument("--strict", action="store_true",
                        help="fail on warnings as well as errors")
    args = parser.parse_args(args_list)
    if not args.files:
        return _run_self_tests()
    reports = []
    failed = False
    for f in args.files:
        try:
            report = analyze_file(f)
        except FraudCheckError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        reports.append(report)
        if report.is_fraud or (args.strict and report.warnings):
            failed = True
        if not args.json:
            print(format_report(report))
    if args.json:
        payload = {
            "files": [r.to_dict() for r in reports],
            "fraud": any(r.is_fraud for r in reports),
            "total_errors": sum(len(r.errors) for r in reports),
            "total_warnings": sum(len(r.warnings) for r in reports),
            "strict": args.strict,
        }
        print(json.dumps(payload, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
