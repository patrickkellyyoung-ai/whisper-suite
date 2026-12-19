"""GBNF grammar parser and pushdown-style matcher for Whisper ATLAS v3.0 (ATLAS3-091-R2).

Parses llama.cpp-style GBNF grammar text into an AST and matches complete
strings against the grammar with a rule-stack (pushdown) matcher. Rule
references push onto the matcher's rule stack; literals, character classes
and repetition consume input. No external process, no llama-server.

Supported syntax:
  name ::= expr            rule definition; "root" is the start rule
  "text"                   literal string with \\n \\t \\r \\" \\\\ \\xHH \\uHHHH escapes
  [a-z0-9_] [^"\\]          character class, ranges, negation
  name                     rule reference
  ( ... )                  grouping
  a | b                    alternation
  e* e+ e?  e{m,n}         repetition (e{m} and e{m,} also accepted)
  # comment                to end of line; a line without "::=" continues the previous rule

Left-recursive rules are not supported (same as llama.cpp's practical limits);
they are detected and rejected at match time rather than looping forever.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Union


class GrammarError(ValueError):
    """Raised for malformed grammars or unknown rule references."""


# ---------------------------------------------------------------- AST nodes

@dataclass(frozen=True)
class Lit:
    text: str


@dataclass(frozen=True)
class CharClass:
    ranges: tuple  # tuple of (lo, hi) code-point pairs
    negate: bool

    def matches(self, ch: str) -> bool:
        c = ord(ch)
        hit = any(lo <= c <= hi for lo, hi in self.ranges)
        return hit != self.negate


@dataclass(frozen=True)
class Ref:
    name: str


@dataclass(frozen=True)
class Seq:
    items: tuple


@dataclass(frozen=True)
class Alt:
    options: tuple


@dataclass(frozen=True)
class Rep:
    node: object
    min: int
    max: Optional[int]  # None = unbounded


Node = Union[Lit, CharClass, Ref, Seq, Alt, Rep]


# ---------------------------------------------------------------- parser

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]*")
_ESC = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "]": "]", "[": "["}


class _Parser:
    def __init__(self, src: str, lineno: int):
        self.s = src
        self.i = 0
        self.lineno = lineno

    def err(self, msg: str) -> GrammarError:
        return GrammarError(f"line {self.lineno}: {msg} (at column {self.i})")

    def ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def at_end(self) -> bool:
        self.ws()
        return self.i >= len(self.s)

    def parse_alt(self) -> Node:
        options = [self.parse_seq()]
        self.ws()
        while self.peek() == "|":
            self.i += 1
            options.append(self.parse_seq())
            self.ws()
        return options[0] if len(options) == 1 else Alt(tuple(options))

    def parse_seq(self) -> Node:
        items = []
        while True:
            self.ws()
            c = self.peek()
            if c in ("", "|", ")"):
                break
            atom = self.parse_atom()
            atom = self.parse_quant(atom)
            items.append(atom)
        if not items:
            raise self.err("empty sequence")
        return items[0] if len(items) == 1 else Seq(tuple(items))

    def parse_quant(self, node: Node) -> Node:
        c = self.peek()
        if c == "*":
            self.i += 1
            return Rep(node, 0, None)
        if c == "+":
            self.i += 1
            return Rep(node, 1, None)
        if c == "?":
            self.i += 1
            return Rep(node, 0, 1)
        if c == "{":
            m = re.compile(r"\{(\d+)(,(\d*))?\}").match(self.s, self.i)
            if not m:
                raise self.err("malformed {m,n} repetition")
            self.i = m.end()
            lo = int(m.group(1))
            if m.group(2) is None:
                hi: Optional[int] = lo
            elif m.group(3):
                hi = int(m.group(3))
            else:
                hi = None
            if hi is not None and hi < lo:
                raise self.err("repetition max below min")
            return Rep(node, lo, hi)
        return node

    def parse_atom(self) -> Node:
        c = self.peek()
        if c == '"':
            return self.parse_literal()
        if c == "[":
            return self.parse_class()
        if c == "(":
            self.i += 1
            inner = self.parse_alt()
            self.ws()
            if self.peek() != ")":
                raise self.err("missing ')'")
            self.i += 1
            return inner
        m = _NAME.match(self.s, self.i)
        if m:
            self.i = m.end()
            return Ref(m.group(0))
        raise self.err(f"unexpected character {c!r}")

    def _read_char(self, stop_quote: str) -> str:
        c = self.peek()
        if c == "":
            raise self.err("unterminated literal or class")
        if c != "\\":
            self.i += 1
            return c
        self.i += 1
        e = self.peek()
        self.i += 1
        if e in _ESC:
            return _ESC[e]
        if e == "x":
            return self._hex(2)
        if e == "u":
            return self._hex(4)
        raise self.err(f"unknown escape \\{e}")

    def _hex(self, n: int) -> str:
        digits = self.s[self.i:self.i + n]
        if len(digits) != n or not re.fullmatch(r"[0-9a-fA-F]+", digits):
            raise self.err("bad hex escape")
        self.i += n
        return chr(int(digits, 16))

    def parse_literal(self) -> Node:
        self.i += 1  # opening quote
        out = []
        while self.peek() != '"':
            out.append(self._read_char('"'))
        self.i += 1
        return Lit("".join(out))

    def parse_class(self) -> Node:
        self.i += 1  # [
        negate = False
        if self.peek() == "^":
            negate = True
            self.i += 1
        ranges = []
        while self.peek() != "]":
            lo = self._read_char("]")
            hi = lo
            if self.peek() == "-" and self.s[self.i + 1:self.i + 2] not in ("]", ""):
                self.i += 1
                hi = self._read_char("]")
            if ord(hi) < ord(lo):
                raise self.err("class range out of order")
            ranges.append((ord(lo), ord(hi)))
        self.i += 1  # ]
        if not ranges:
            raise self.err("empty character class")
        return CharClass(tuple(ranges), negate)


# ---------------------------------------------------------------- grammar

class Grammar:
    def __init__(self, rules: dict[str, Node]):
        self.rules: dict[str, Node] = rules
        self._check_refs()

    def _check_refs(self) -> None:
        if "root" not in self.rules:
            raise GrammarError("grammar has no 'root' rule")
        for name, node in self.rules.items():
            for ref in _refs(node):
                if ref not in self.rules:
                    raise GrammarError(f"rule {name!r} references undefined rule {ref!r}")

    @classmethod
    def parse(cls, text: str) -> "Grammar":
        rules: dict[str, Node] = {}
        current: Optional[str] = None
        buffers: dict[str, list[str]] = {}
        for lineno, raw in enumerate(text.splitlines(), start=1):
            line = _strip_comment(raw).strip()
            if not line:
                continue
            if "::=" in line:
                name, _, body = line.partition("::=")
                name = name.strip()
                if not _NAME.fullmatch(name):
                    raise GrammarError(f"line {lineno}: bad rule name {name!r}")
                if name in buffers:
                    raise GrammarError(f"line {lineno}: duplicate rule {name!r}")
                current = name
                buffers[name] = [body]
            else:
                if current is None:
                    raise GrammarError(f"line {lineno}: continuation before any rule")
                buffers[current].append(line)
        for name, parts in buffers.items():
            src = " ".join(parts).strip()
            p = _Parser(src, 0)
            node = p.parse_alt()
            if not p.at_end():
                raise GrammarError(f"rule {name!r}: trailing input at column {p.i}")
            rules[name] = node
        return cls(rules)

    def fullmatch(self, text: str) -> bool:
        """True if the whole text is derivable from the 'root' rule."""
        memo: dict[tuple, frozenset] = {}
        in_progress: set[tuple] = set()
        ends = self._ends(self.rules["root"], text, 0, memo, in_progress, ("root",))
        return len(text) in ends

    def _ends(self, node: Node, s: str, pos: int, memo, in_progress, stack) -> frozenset:
        if isinstance(node, Lit):
            return frozenset({pos + len(node.text)}) if s.startswith(node.text, pos) else frozenset()
        if isinstance(node, CharClass):
            return frozenset({pos + 1}) if pos < len(s) and node.matches(s[pos]) else frozenset()
        if isinstance(node, Seq):
            cur = frozenset({pos})
            for item in node.items:
                nxt: set[int] = set()
                for p in cur:
                    nxt |= self._ends(item, s, p, memo, in_progress, stack)
                cur = frozenset(nxt)
                if not cur:
                    break
            return cur
        if isinstance(node, Alt):
            out: set[int] = set()
            for opt in node.options:
                out |= self._ends(opt, s, pos, memo, in_progress, stack)
            return frozenset(out)
        if isinstance(node, Rep):
            return self._rep_ends(node, s, pos, memo, in_progress, stack)
        if isinstance(node, Ref):
            key = (node.name, pos)
            if key in memo:
                return memo[key]
            if key in in_progress:
                raise GrammarError(f"left recursion through rule {node.name!r} is not supported")
            in_progress.add(key)
            try:
                result = self._ends(self.rules[node.name], s, pos, memo, in_progress, stack + (node.name,))
            finally:
                in_progress.discard(key)
            memo[key] = result
            return result
        raise GrammarError(f"unknown node {node!r}")

    def _rep_ends(self, node: Rep, s: str, pos: int, memo, in_progress, stack) -> frozenset:
        # Each iteration consumes at least one char unless the child is empty-matching.
        # Empty-matching iterations only matter for satisfying min, so the level cap is
        # min + remaining length + 1, which covers every distinct end position.
        cap = node.max if node.max is not None else node.min + (len(s) - pos) + 1
        cur = {pos}
        result: set[int] = set()
        for k in range(cap + 1):
            if k >= node.min:
                result |= cur
            if k == cap:
                break
            nxt: set[int] = set()
            for p in cur:
                nxt |= self._ends(node.node, s, p, memo, in_progress, stack)
            if not nxt:
                break
            cur = nxt
        return frozenset(result)


def _strip_comment(line: str) -> str:
    """Remove a trailing # comment, ignoring # inside double-quoted literals or [...] classes."""
    in_str = in_class = False
    i = 0
    while i < len(line):
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if in_str:
            if c == '"':
                in_str = False
        elif in_class:
            if c == "]":
                in_class = False
        elif c == '"':
            in_str = True
        elif c == "[":
            in_class = True
        elif c == "#":
            return line[:i]
        i += 1
    return line


def _refs(node: Node):
    if isinstance(node, Ref):
        yield node.name
    elif isinstance(node, (Seq, Alt)):
        for child in (node.items if isinstance(node, Seq) else node.options):
            yield from _refs(child)
    elif isinstance(node, Rep):
        yield from _refs(node.node)


def compile_grammar(text: str) -> Grammar:
    """Parse GBNF text into a Grammar. Raises GrammarError on bad input."""
    return Grammar.parse(text)


__all__ = ["Grammar", "GrammarError", "compile_grammar", "Lit", "CharClass", "Ref", "Seq", "Alt", "Rep"]
