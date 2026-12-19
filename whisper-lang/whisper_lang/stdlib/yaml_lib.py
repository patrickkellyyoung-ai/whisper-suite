"""Whisper stdlib: YAML config parser & emitter (WHISP-308).

Config-grade YAML with zero external dependencies.  Everything takes and returns
**Whisper runtime values** (``whisper_lang.vm.values``) and reports failure as a
``Result`` instead of raising: ``Result(True, value)`` or
``Result(False, Map{code, message, line, column})``.

Parsing
    ``yaml_parse(text)`` parses the first document of a YAML stream,
    ``yaml_parse_all(text)`` returns ``List`` of every ``---``-separated document.
    Supported: block mappings and sequences nested by indentation, ``- key: value``
    compact list items, flow collections (``[a, b]``, ``{a: 1}``), plain scalars
    (null/``~``, true/false/yes/no/on/off, decimal/hex/octal/binary ints, floats
    incl. ``.inf``/``.nan``, everything else a string), single/double quoted
    strings with escapes, literal (``|``) and folded (``>``) block scalars with
    chomping indicators (``-``/``+``), comments, and blank lines.  ``null`` maps to
    ``Option(None)``; integers to ``Int`` and other numbers to ``Float``, matching
    ``std.json``.  Duplicate keys, tab indentation, bad indentation and unterminated
    quotes are errors carrying the 1-based line and column.

Emitting
    ``yaml_emit(value)`` renders ``Map``/``List``/scalars as block YAML; strings are
    quoted whenever a plain scalar would have been re-typed.  ``parse(emit(v)) == v``
    for every supported value (covered by the acceptance tests).

Files
    ``yaml_read_file`` / ``yaml_write_file`` wrap the parser and emitter with
    UTF-8 I/O.  ``to_value`` / ``from_value`` convert plain Python objects.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

from whisper_lang.vm.values import Bool, Float, Int, List, Map, Option, Result, Str, Struct, wmap

__all__ = ["yaml_parse", "yaml_parse_all", "yaml_emit", "yaml_read_file", "yaml_write_file",
           "to_value", "from_value", "ok", "err", "DEFAULT_MAX_DEPTH"]

DEFAULT_MAX_DEPTH = 64


# ====================================================================== Result helpers
def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, line: int = 0, column: int = 0) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)),
                               (Str("line"), Int(line)), (Str("column"), Int(column))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, line: int = 0, column: int = 0) -> None:
        super().__init__(message)
        self.code, self.message, self.line, self.column = code, message, line, column

    def result(self) -> Result:
        return err(self.code, self.message, self.line, self.column)


# ====================================================================== lexical helpers
_ESCAPES = {"0": "\0", "a": "\a", "b": "\b", "t": "\t", "n": "\n", "v": "\v", "f": "\f",
            "r": "\r", "e": "\x1b", " ": " ", '"': '"', "/": "/", "\\": "\\", "N": "\x85",
            "_": "\xa0", "L": "\u2028", "P": "\u2029"}

_DOC_START = re.compile(r"^---(?:\s+#.*)?\s*$")
_DOC_END = re.compile(r"^\.\.\.(?:\s+#.*)?\s*$")
_INT_RE = re.compile(r"^[+-]?(?:0x[0-9a-fA-F_]+|0o[0-7_]+|0b[01_]+|[0-9][0-9_]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:(?:[0-9][0-9_]*)?\.[0-9][0-9_]*(?:[eE][+-]?[0-9]+)?"
                       r"|[0-9][0-9_]*[eE][+-]?[0-9]+"
                       r"|\.(?:inf|Inf|INF))$")
_SPECIAL_FLOATS = {"nan": math.nan, ".nan": math.nan, ".NaN": math.nan, ".NAN": math.nan,
                   "inf": math.inf, ".inf": math.inf, ".Inf": math.inf, ".INF": math.inf,
                   "+.inf": math.inf, "-.inf": -math.inf}
_RESERVED_STRINGS = {"true", "false", "yes", "no", "on", "off", "null", "~", "y", "n", ""}
_PLAIN_SAFE = re.compile(r"[A-Za-z_][A-Za-z0-9_./\- ]*")


def _strip_comment(text: str) -> str:
    """Drop a trailing ``#`` comment that is outside quotes (and preceded by space or line start)."""
    quote: Optional[str] = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if quote == '"' and ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch == "#" and (i == 0 or text[i - 1] in " \t"):
            return text[:i]
        i += 1
    return text


def _indent_of(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _parse_quoted(text: str, start: int) -> tuple[str, int]:
    """Parse a quoted scalar beginning at ``text[start]``; return (value, index after closing quote)."""
    quote = text[start]
    out: list[str] = []
    i = start + 1
    if quote == "'":
        while i < len(text):
            if text[i] == "'":
                if i + 1 < len(text) and text[i + 1] == "'":
                    out.append("'")
                    i += 2
                    continue
                return "".join(out), i + 1
            out.append(text[i])
            i += 1
        raise _Fail("quote", "unterminated single-quoted string")
    while i < len(text):
        ch = text[i]
        if ch == '"':
            return "".join(out), i + 1
        if ch != "\\":
            out.append(ch)
            i += 1
            continue
        i += 1
        if i >= len(text):
            raise _Fail("quote", "unterminated escape sequence")
        esc = text[i]
        if esc in _ESCAPES:
            out.append(_ESCAPES[esc])
            i += 1
        elif esc in "xuU":
            width = {"x": 2, "u": 4, "U": 8}[esc]
            digits = text[i + 1:i + 1 + width]
            if len(digits) != width or not re.fullmatch(r"[0-9a-fA-F]+", digits):
                raise _Fail("escape", "bad \\%s escape" % esc)
            out.append(chr(int(digits, 16)))
            i += 1 + width
        else:
            raise _Fail("escape", "unknown escape \\%s" % esc)
    raise _Fail("quote", "unterminated double-quoted string")


def _unquote_key(raw: str) -> str:
    if raw and raw[0] in "\"'":
        value, end = _parse_quoted(raw, 0)
        if end != len(raw):
            raise _Fail("key", "trailing characters after quoted key")
        return value
    return raw


def _split_key(text: str) -> Optional[tuple[str, str]]:
    """Split ``key: value`` at the first top-level colon followed by space/end."""
    quote: Optional[str] = None
    depth = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if quote:
            if quote == '"' and ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "?" and i == 0 and (len(text) == 1 or text[1] in " \t"):
            raise _Fail("key", "complex mapping keys are not supported")
        elif ch == ":" and depth == 0 and (i + 1 == len(text) or text[i + 1] in " \t"):
            raw_key = text[:i].strip()
            if not raw_key:
                raise _Fail("key", "empty mapping key")
            return _unquote_key(raw_key), text[i + 1:].strip()
        i += 1
    return None


def _resolve_plain(text: str) -> Any:
    lowered = text.lower()
    if lowered in ("", "~", "null"):
        return Option(None)
    if lowered in ("true", "yes", "on"):
        return Bool(True)
    if lowered in ("false", "no", "off"):
        return Bool(False)
    if text in _SPECIAL_FLOATS:
        return Float(_SPECIAL_FLOATS[text])
    if lowered in (".nan",):
        return Float(math.nan)
    if _INT_RE.fullmatch(text):
        clean = text.replace("_", "")
        sign = -1 if clean.startswith("-") else 1
        body = clean.lstrip("+-")
        base = 10
        if body[:2].lower() == "0x":
            base, body = 16, body[2:]
        elif body[:2].lower() == "0o":
            base, body = 8, body[2:]
        elif body[:2].lower() == "0b":
            base, body = 2, body[2:]
        return Int(sign * int(body, base))
    if _FLOAT_RE.fullmatch(text):
        return Float(float(text.replace("_", "")))
    return Str(text)


# ====================================================================== flow collections
class _Flow:
    def __init__(self, text: str, line: int) -> None:
        self.s = text
        self.i = 0
        self.line = line

    def _ws(self) -> None:
        while self.i < len(self.s) and self.s[self.i] in " \t":
            self.i += 1

    def parse(self) -> Any:
        value = self._value(0)
        self._ws()
        if self.i != len(self.s):
            raise _Fail("flow", "trailing characters after flow collection",
                        self.line, self.i + 1)
        return value

    def _value(self, depth: int) -> Any:
        self._ws()
        if self.i >= len(self.s):
            raise _Fail("flow", "unexpected end of flow collection", self.line, self.i + 1)
        ch = self.s[self.i]
        if ch == "[":
            return self._seq(depth + 1)
        if ch == "{":
            return self._map(depth + 1)
        if ch in "\"'":
            text, end = _parse_quoted(self.s, self.i)
            self.i = end
            return Str(text)
        return _resolve_plain(self._plain())

    def _plain(self) -> str:
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in ",]}":
            self.i += 1
        return self.s[start:self.i].strip()

    def _seq(self, depth: int) -> List:
        if depth > DEFAULT_MAX_DEPTH:
            raise _Fail("depth", "nesting deeper than %d levels" % DEFAULT_MAX_DEPTH,
                        self.line, self.i + 1)
        self.i += 1
        items: list[Any] = []
        self._ws()
        if self.i < len(self.s) and self.s[self.i] == "]":
            self.i += 1
            return List(tuple(items))
        while True:
            items.append(self._value(depth))
            self._ws()
            if self.i >= len(self.s):
                raise _Fail("flow", "unterminated flow sequence", self.line, self.i + 1)
            ch = self.s[self.i]
            self.i += 1
            if ch == "]":
                return List(tuple(items))
            if ch != ",":
                raise _Fail("flow", "expected ',' or ']' in flow sequence", self.line, self.i)
            self._ws()
            if self.i < len(self.s) and self.s[self.i] == "]":
                raise _Fail("flow", "trailing comma in flow sequence", self.line, self.i + 1)

    def _map(self, depth: int) -> Map:
        if depth > DEFAULT_MAX_DEPTH:
            raise _Fail("depth", "nesting deeper than %d levels" % DEFAULT_MAX_DEPTH,
                        self.line, self.i + 1)
        self.i += 1
        pairs: list[tuple[Any, Any]] = []
        seen: set[str] = set()
        self._ws()
        if self.i < len(self.s) and self.s[self.i] == "}":
            self.i += 1
            return wmap(pairs)
        while True:
            self._ws()
            if self.i < len(self.s) and self.s[self.i] in "\"'":
                key, self.i = _parse_quoted(self.s, self.i)
            else:
                start = self.i
                while self.i < len(self.s) and self.s[self.i] not in ":,}":
                    self.i += 1
                key = self.s[start:self.i].strip()
            self._ws()
            if self.i >= len(self.s) or self.s[self.i] != ":":
                raise _Fail("flow", "expected ':' in flow mapping", self.line, self.i + 1)
            self.i += 1
            if key in seen:
                raise _Fail("duplicate", "duplicate key %r" % key, self.line, self.i + 1)
            seen.add(key)
            pairs.append((Str(key), self._value(depth)))
            self._ws()
            if self.i >= len(self.s):
                raise _Fail("flow", "unterminated flow mapping", self.line, self.i + 1)
            ch = self.s[self.i]
            self.i += 1
            if ch == "}":
                return wmap(pairs)
            if ch != ",":
                raise _Fail("flow", "expected ',' or '}' in flow mapping", self.line, self.i)
            self._ws()
            if self.i < len(self.s) and self.s[self.i] == "}":
                raise _Fail("flow", "trailing comma in flow mapping", self.line, self.i + 1)


# ====================================================================== block parser
class _Token:
    __slots__ = ("indent", "text", "lineno", "raw_index", "tab")

    def __init__(self, indent: int, text: str, lineno: int, raw_index: int,
                 tab: bool = False) -> None:
        self.indent, self.text, self.lineno, self.raw_index = indent, text, lineno, raw_index
        self.tab = tab


class _DocParser:
    def __init__(self, raw: list[str], base_line: int) -> None:
        self.raw = raw
        self.base_line = base_line
        self.tokens = self._tokenize()

    # -- lexing -----------------------------------------------------------------
    def _tokenize(self) -> list[_Token]:
        tokens: list[_Token] = []
        for index, line in enumerate(self.raw):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = _indent_of(line)
            text = _strip_comment(line[indent:]).strip()
            if not text:
                continue
            tab = len(line) > indent and line[indent] == "\t"
            tokens.append(_Token(indent, text, self.base_line + index, index, tab))
        return tokens

    def _check_depth(self, depth: int) -> None:
        if depth > DEFAULT_MAX_DEPTH:
            raise _Fail("depth", "nesting deeper than %d levels" % DEFAULT_MAX_DEPTH)

    # -- entry ------------------------------------------------------------------
    def parse(self) -> Any:
        if not self.tokens:
            return Option(None)
        first = self.tokens[0]
        if first.tab or first.text.startswith("\t"):
            raise _Fail("indent", "tab characters may not be used for indentation",
                        first.lineno, 1)
        if len(self.tokens) == 1 and not self._is_seq_entry(first.text) \
                and _split_key(first.text) is None:
            return self._inline(first.text, first.lineno)
        value, pos = self._block(0, first.indent, 0)
        if pos != len(self.tokens):
            extra = self.tokens[pos]
            raise _Fail("indent", "unexpected content or inconsistent indentation",
                        extra.lineno, extra.indent + 1)
        return value

    @staticmethod
    def _is_seq_entry(text: str) -> bool:
        return text == "-" or text.startswith("- ")

    # -- block structures -------------------------------------------------------
    def _block(self, pos: int, indent: int, depth: int) -> tuple[Any, int]:
        self._check_depth(depth)
        token = self.tokens[pos]
        if token.tab or token.text.startswith("\t"):
            raise _Fail("indent", "tab characters may not be used for indentation",
                        token.lineno, 1)
        if self._is_seq_entry(token.text):
            return self._sequence(pos, indent, depth)
        return self._mapping(pos, indent, depth)

    def _mapping(self, pos: int, indent: int, depth: int) -> tuple[Map, int]:
        pairs: list[tuple[Any, Any]] = []
        seen: set[str] = set()
        while pos < len(self.tokens):
            token = self.tokens[pos]
            if token.indent < indent:
                break
            if token.tab:
                raise _Fail("indent", "tab characters may not be used for indentation",
                            token.lineno, 1)
            if token.indent > indent:
                raise _Fail("indent", "unexpected indentation", token.lineno, token.indent + 1)
            if self._is_seq_entry(token.text):
                raise _Fail("indent", "sequence entry where a mapping key was expected",
                            token.lineno, token.indent + 1)
            try:
                split = _split_key(token.text)
            except _Fail as failure:
                failure.line, failure.column = token.lineno, token.indent + 1
                raise
            if split is None:
                raise _Fail("syntax", "expected 'key: value'", token.lineno, token.indent + 1)
            key, rest = split
            if key in seen:
                raise _Fail("duplicate", "duplicate key %r" % key, token.lineno, token.indent + 1)
            seen.add(key)
            pos += 1
            if rest == "":
                if pos < len(self.tokens) and self.tokens[pos].indent > indent:
                    value, pos = self._block(pos, self.tokens[pos].indent, depth + 1)
                elif pos < len(self.tokens) and self.tokens[pos].indent == indent \
                        and self._is_seq_entry(self.tokens[pos].text):
                    value, pos = self._sequence(pos, indent, depth + 1)
                else:
                    value = Option(None)
            elif rest[0] in "|>":
                value, pos = self._block_scalar(rest, token, indent, pos)
            else:
                value = self._inline(rest, token.lineno)
            pairs.append((Str(key), value))
        return wmap(pairs), pos

    def _sequence(self, pos: int, indent: int, depth: int) -> tuple[List, int]:
        self._check_depth(depth)
        items: list[Any] = []
        while pos < len(self.tokens):
            token = self.tokens[pos]
            if token.indent < indent:
                break
            if token.tab:
                raise _Fail("indent", "tab characters may not be used for indentation",
                            token.lineno, 1)
            if token.indent > indent:
                raise _Fail("indent", "unexpected indentation in sequence",
                            token.lineno, token.indent + 1)
            if not self._is_seq_entry(token.text):
                break
            content = token.text[1:].lstrip()
            child_indent = indent + (len(token.text) - len(content))
            pos += 1
            if content == "":
                if pos < len(self.tokens) and self.tokens[pos].indent > indent:
                    value, pos = self._block(pos, self.tokens[pos].indent, depth + 1)
                else:
                    value = Option(None)
            elif content[0] in "|>":
                value, pos = self._block_scalar(content, token, indent, pos)
            elif self._is_seq_entry(content) or _split_key(content) is not None:
                sub = [_Token(child_indent, content, token.lineno, token.raw_index, token.tab)]
                while pos < len(self.tokens) and self.tokens[pos].indent > indent:
                    sub.append(self.tokens[pos])
                    pos += 1
                value = _SubParser(sub, depth + 1).parse()
            else:
                value = self._inline(content, token.lineno)
            items.append(value)
        return List(tuple(items)), pos

    # -- scalars ----------------------------------------------------------------
    def _inline(self, text: str, line: int) -> Any:
        if text[0] in "&*":
            raise _Fail("unsupported", "anchors and aliases are not supported", line, 1)
        if text[0] in "[{":
            return _Flow(text, line).parse()
        if text[0] in "\"'":
            try:
                value, end = _parse_quoted(text, 0)
            except _Fail as failure:
                if not failure.line:
                    failure.line, failure.column = line, 1
                raise
            if end != len(text):
                raise _Fail("syntax", "trailing characters after quoted scalar", line, end + 1)
            return Str(value)
        return _resolve_plain(text)

    def _block_scalar(self, header: str, token: _Token, parent_indent: int,
                      pos: int) -> tuple[Str, int]:
        match = re.fullmatch(r"([|>])([1-9]?)([+-]?)([1-9]?)", header)
        if not match:
            raise _Fail("scalar", "invalid block scalar header %r" % header,
                        token.lineno, token.indent + 1)
        style = match.group(1)
        digits = match.group(2) or match.group(4)
        chomp = match.group(3)
        explicit = int(digits) if digits else 0

        start = token.raw_index + 1
        end = start
        while end < len(self.raw):
            line = self.raw[end]
            if line.strip() == "" or _indent_of(line) > parent_indent:
                end += 1
                continue
            break
        body_raw = self.raw[start:end]
        non_blank = [line for line in body_raw if line.strip()]
        if explicit:
            content_indent = parent_indent + explicit
        elif non_blank:
            content_indent = min(_indent_of(line) for line in non_blank)
        else:
            content_indent = parent_indent + 1
        body: list[str] = []
        for line in body_raw:
            if line.strip() == "":
                body.append("")
            elif len(line) >= content_indent:
                body.append(line[content_indent:])
            else:
                body.append(line.lstrip(" "))

        text = "\n".join(body)
        trailing = len(text) - len(text.rstrip("\n"))
        core = text.rstrip("\n")
        if style == ">":
            core = _fold(core)
        if chomp == "-":
            text = core
        elif chomp == "+":
            text = core + "\n" * (trailing + 1) if body else ""
        else:
            text = core + "\n" if core else ""

        new_pos = pos
        while new_pos < len(self.tokens) and self.tokens[new_pos].raw_index < end:
            new_pos += 1
        return Str(text), new_pos


class _SubParser(_DocParser):
    """Parse an in-memory token run produced by a compact ``- key: value`` item."""

    def __init__(self, tokens: list[_Token], depth: int) -> None:
        self.raw = []
        self.base_line = tokens[0].lineno if tokens else 1
        self.tokens = tokens
        self.depth = depth

    def parse(self) -> Any:
        value, pos = self._block(0, self.tokens[0].indent, self.depth)
        if pos != len(self.tokens):
            extra = self.tokens[pos]
            raise _Fail("indent", "unexpected content or inconsistent indentation",
                        extra.lineno, extra.indent + 1)
        return value


def _fold(text: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == "\n":
            j = i
            while j < len(text) and text[j] == "\n":
                j += 1
            out.append(" " if j - i == 1 else "\n" * (j - i - 1))
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


# ====================================================================== documents
def _split_documents(text: str) -> list[tuple[list[str], int]]:
    if text.startswith("\ufeff"):
        text = text[1:]
    raw = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    docs: list[tuple[list[str], int]] = []
    current: list[str] = []
    base = 1
    for index, line in enumerate(raw):
        stripped = line.strip()
        if _DOC_START.match(stripped):
            if any(item.strip() for item in current):
                docs.append((current, base))
            current = []
            base = index + 2
            continue
        if _DOC_END.match(stripped):
            docs.append((current, base))
            current = []
            base = index + 2
            continue
        current.append(line)
    if any(item.strip() for item in current) or not docs:
        docs.append((current, base))
    return docs


def _parse_all(text: str) -> list[Any]:
    documents = []
    for raw, base in _split_documents(text):
        documents.append(_DocParser(raw, base).parse())
    return documents


def yaml_parse(text: str) -> Result:
    """Parse the first YAML document in ``text``; see the module docstring."""
    if not isinstance(text, str):
        return err("type", "yaml_parse expects a string")
    try:
        return ok(_DocParser(*_split_documents(text)[0]).parse())
    except _Fail as failure:
        return failure.result()


def yaml_parse_all(text: str) -> Result:
    """Parse every ``---``-separated document into a ``List``."""
    if not isinstance(text, str):
        return err("type", "yaml_parse_all expects a string")
    try:
        return ok(List(tuple(_parse_all(text))))
    except _Fail as failure:
        return failure.result()


# ====================================================================== emitter
def _double_quote(text: str) -> str:
    out = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7f:
            out.append("\\x%02x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _scalar_text(text: str) -> str:
    if text and _PLAIN_SAFE.fullmatch(text) and not text.endswith(" ") \
            and text.lower() not in _RESERVED_STRINGS:
        return text
    return _double_quote(text)


def _unsupported(value: Any, where: str) -> _Fail:
    kind = type(value).__name__
    return _Fail("unsupported", "cannot emit %s as YAML (%s)" % (kind, where))


def _inline(value: Any) -> str:
    if isinstance(value, Str):
        return _scalar_text(value.text)
    if isinstance(value, Bool):
        return "true" if value.n else "false"
    if isinstance(value, Int):
        return str(value.n)
    if isinstance(value, Float):
        number = value.n
        if math.isnan(number):
            return ".nan"
        if math.isinf(number):
            return ".inf" if number > 0 else "-.inf"
        return repr(number)
    if isinstance(value, Option):
        if value.value is None:
            return "null"
        return _inline(value.value)
    if isinstance(value, Map):
        if not value.items:
            return "{}"
        raise _unsupported(value, "inline mapping")
    if isinstance(value, List):
        if not value.items:
            return "[]"
        raise _unsupported(value, "inline sequence")
    if isinstance(value, Struct):
        return _inline(wmap([(Str(name), item) for name, item in value.fields]))
    raise _unsupported(value, "unknown type")


def _emit(value: Any, level: int, step: int) -> list[str]:
    pad = " " * level
    lines: list[str] = []
    if isinstance(value, Struct):
        value = wmap([(Str(name), item) for name, item in value.fields])
    if isinstance(value, Map):
        if not value.items:
            return [pad + "{}"]
        for key, item in sorted(value.items, key=lambda pair: pair[0].format()):
            if not isinstance(key, Str):
                raise _unsupported(key, "mapping key")
            name = _scalar_text(key.text)
            if isinstance(item, Struct):
                item = wmap([(Str(field), inner) for field, inner in item.fields])
            if isinstance(item, (Map, List)) and item.items:
                lines.append("%s%s:" % (pad, name))
                lines.extend(_emit(item, level + step, step))
            else:
                lines.append("%s%s: %s" % (pad, name, _inline(item)))
        return lines
    if isinstance(value, List):
        if not value.items:
            return [pad + "[]"]
        for item in value.items:
            if isinstance(item, Struct):
                item = wmap([(Str(field), inner) for field, inner in item.fields])
            if isinstance(item, (Map, List)) and item.items:
                sub = _emit(item, level + step, step)
                sub[0] = pad + "- " + sub[0][level + step:]
                lines.extend(sub)
            else:
                lines.append("%s- %s" % (pad, _inline(item)))
        return lines
    lines.append(pad + _inline(value))
    return lines


def yaml_emit(value: Any, indent: int = 2) -> Result:
    """Render a Whisper value as block YAML (``Str`` payload on success)."""
    if not isinstance(indent, int) or indent < 1:
        return err("indent", "indent must be a positive integer")
    try:
        return ok(Str("\n".join(_emit(value, 0, indent)) + "\n"))
    except _Fail as failure:
        return failure.result()


# ====================================================================== files & python values
def yaml_read_file(path: str | Path) -> Result:
    """Read and parse a UTF-8 YAML file."""
    try:
        return yaml_parse(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        return err("io", "cannot read %s: %s" % (path, exc.strerror or exc))


def yaml_write_file(path: str | Path, value: Any) -> Result:
    """Emit ``value`` to ``path`` as UTF-8 YAML; returns the written path."""
    rendered = yaml_emit(value)
    if not rendered.ok:
        return rendered
    try:
        target = Path(path)
        target.write_text(rendered.value.text, encoding="utf-8")
        return ok(Str(str(target)))
    except OSError as exc:
        return err("io", "cannot write %s: %s" % (path, exc.strerror or exc))


def to_value(obj: Any) -> Any:
    """Convert plain Python data (dict/list/str/int/float/bool/None) to Whisper values."""
    if obj is None:
        return Option(None)
    if isinstance(obj, bool):
        return Bool(obj)
    if isinstance(obj, int):
        return Int(obj)
    if isinstance(obj, float):
        return Float(obj)
    if isinstance(obj, Str):
        return obj
    if isinstance(obj, str):
        return Str(obj)
    if isinstance(obj, (Map, List, Option)):
        return obj
    if isinstance(obj, dict):
        return wmap([(Str(str(key)), to_value(item)) for key, item in obj.items()])
    if isinstance(obj, (list, tuple)):
        return List(tuple(to_value(item) for item in obj))
    raise TypeError("cannot convert %s to a Whisper value" % type(obj).__name__)


def from_value(value: Any) -> Any:
    """Convert Whisper values back to plain Python data (``Option(None)`` -> ``None``)."""
    if isinstance(value, Str):
        return value.text
    if isinstance(value, Bool):
        return value.n
    if isinstance(value, Int):
        return value.n
    if isinstance(value, Float):
        return value.n
    if isinstance(value, Option):
        return None if value.value is None else from_value(value.value)
    if isinstance(value, Map):
        return {from_value(key): from_value(item) for key, item in value.items}
    if isinstance(value, List):
        return [from_value(item) for item in value.items]
    if isinstance(value, Struct):
        return {name: from_value(item) for name, item in value.fields}
    return value


# ====================================================================== self test
def main() -> None:
    document = """
# service config
service:
  name: billing-api
  port: 8080
  debug: true
  ratio: 0.75
  tags: [http, json, v2]
  owners:
    - name: Kelly
      role: lead
    - name: Mira
      role: build
  banner: |
    line one
    line two
"""
    parsed = yaml_parse(document)
    if not parsed.ok:
        raise SystemExit("parse failed: %s" % parsed.value)
    emitted = yaml_emit(parsed.value)
    if not emitted.ok:
        raise SystemExit("emit failed: %s" % emitted.value)
    again = yaml_parse(emitted.value.text)
    if not again.ok or again.value != parsed.value:
        raise SystemExit("round trip mismatch")
    print("WHISP-308 YAML OK: parsed, emitted and round-tripped %d top-level keys"
          % len(parsed.value.items))


if __name__ == "__main__":
    main()
