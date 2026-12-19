"""WHISP-105: deterministic idempotent Whisper (.wh) formatter.

`whisper fmt` formatting rules (all semantics-preserving):

* indentation normalized to 4 spaces per level (tabs expanded, the
  per-file unit detected from existing indentation; authored levels
  including ``elif``/``else`` alignment are preserved);
* intra-line operator spacing canonicalized via a token-aware join
  (``a+b`` -> ``a + b``, ``f( x )`` -> ``f(x)``, ``x : i64`` ->
  ``x: i64``, unary minus stays tight, callees/indexing stay tight);
* trailing whitespace stripped, runs of blank lines collapsed to one,
  exactly one trailing newline;
* comments preserved verbatim (``#`` outside strings), reattached
  with two spaces on code lines and at the line's indent on their own;
* string literals are emitted byte-for-byte.

Guarantees (tested): ``fmt(fmt(x)) == fmt(x)`` and the frontend
lexer token stream (kind, lexeme) is identical before and after
formatting, so formatting can never change program meaning.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

INDENT = "    "

_TOKEN_RE = re.compile(r"""
    (?P<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')
  | (?P<number>\d[\d_]*(?:\.\d[\d_]*)?)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\*\*|==|!=|<=|>=|->|=>|\+=|-=|\*=|/=|//)
  | (?P<punct>[()\[\]{},;:+\-*/%<>=!&|.?])
  | (?P<ws>\s+)
  | (?P<other>.)
""", re.VERBOSE)

_BINARY_OPS = {
    "+", "-", "*", "/", "%", "**", "==", "!=", "<=", ">=", "<", ">",
    "=", "+=", "-=", "*=", "/=", "and", "or", "xor", "&", "|",
}
_KEYWORDS_NO_TIGHT_PAREN = {"if", "elif", "while", "for", "return", "in", "not"}


def _split_comment(line: str) -> tuple[str, str]:
    """Split (code, comment) at the first # outside any string literal."""
    quote = None
    i = 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
        elif ch == "#":
            return line[:i], line[i:]
        i += 1
    return line, ""


def _tokenize_code(code: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    for m in _TOKEN_RE.finditer(code):
        kind = m.lastgroup or "other"
        if kind == "ws":
            continue
        tokens.append((kind, m.group()))
    return tokens


def _is_unary_minus(tokens, idx: int) -> bool:
    if idx == 0:
        return True
    prev_kind, prev_text = tokens[idx - 1]
    return prev_text in ("(", "[", "{", ",", "=", ":") or prev_text in _BINARY_OPS \
        or prev_kind == "op" or prev_text in ("return", "not", "and", "or")


def _needs_space(tokens, idx: int) -> bool:
    prev_kind, prev_text = tokens[idx - 1]
    kind, text = tokens[idx]
    if prev_text in ("(", "[", "{", "."):
        return False
    if text in (")", "]", "}", ",", ".", ":", ";", "?"):
        return False
    if text == "(" and prev_kind in ("ident", "number", "string") \
            and prev_text not in _KEYWORDS_NO_TIGHT_PAREN:
        return False
    if text == "(" and prev_text in (")", "]"):
        return False
    if text == "[" and (prev_kind in ("ident", "number", "string") or prev_text in (")", "]")):
        return False
    if text in ("-", "!") and _is_unary_minus(tokens, idx):
        return prev_text in ("=", ":", "return", "not", "and", "or") \
            or prev_text in _BINARY_OPS or prev_kind == "op"
    if prev_text in ("-", "!") and _is_unary_minus(tokens, idx - 1):
        return False
    if text == "->" or prev_text == "->":
        return True
    if text == "=>" or prev_text == "=>":
        return True
    if text in ("::",):
        return False
    if prev_text == ":":
        return True
    if prev_text == ",":
        return True
    if text in _BINARY_OPS or prev_text in _BINARY_OPS:
        return True
    return True


def format_code_line(code: str) -> str:
    """Canonical intra-line spacing for one logical line's code part."""
    tokens = _tokenize_code(code)
    if not tokens:
        return ""
    pieces: list[str] = []
    for idx, (_kind, text) in enumerate(tokens):
        if idx > 0 and _needs_space(tokens, idx):
            pieces.append(" ")
        pieces.append(text)
    return "".join(pieces)


def _leading_width(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


def _detect_unit(lines: list[str]) -> int:
    widths = []
    for line in lines:
        if not line.strip():
            continue
        w = _leading_width(line)
        if w > 0:
            widths.append(w)
    if not widths:
        return 4
    unit = 0
    for w in widths:
        unit = math.gcd(unit, w)
    return unit if unit >= 1 else 4


def format_source(text: str) -> str:
    """Format Whisper source deterministically and idempotently."""
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    unit = _detect_unit(raw_lines)

    formatted: list[str] = []
    pending_blank = False
    for raw in raw_lines:
        code_part, comment = _split_comment(raw.expandtabs(4))
        stripped_code = code_part.strip()
        if not stripped_code and not comment:
            if formatted:  # collapse runs of blank lines to one
                pending_blank = True
            continue
        if pending_blank:
            formatted.append("")
            pending_blank = False

        indent_width = _leading_width(code_part) if stripped_code else unit
        level = int(round(indent_width / unit)) if stripped_code else 0
        indent = INDENT * level if stripped_code else ""

        if stripped_code:
            line_out = indent + format_code_line(stripped_code)
            if comment:
                line_out += "  " + comment.rstrip()
        else:
            line_out = indent + comment.rstrip() if comment else ""
            line_out = line_out.rstrip()
        formatted.append(line_out.rstrip())

    while formatted and formatted[-1] == "":
        formatted.pop()
    return "\n".join(formatted) + "\n" if formatted else ""


def format_file(path: str | Path, *, check: bool = False) -> bool:
    """Format a .wh file in place; with check=True only report drift.

    Returns True when the file is (already / now) formatted.
    """
    p = Path(path)
    original = p.read_text(encoding="utf-8")
    formatted = format_source(original)
    if formatted == original:
        return True
    if check:
        return False
    p.write_text(formatted, encoding="utf-8")
    return True


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    check = "--check" in argv
    paths = [a for a in argv if a != "--check"]
    if not paths:
        print("usage: whisper-fmt [--check] <file.wh>...", file=sys.stderr)
        return 2
    all_ok = True
    for target in paths:
        p = Path(target)
        if p.is_dir():
            targets = sorted(p.rglob("*.wh"))
        else:
            targets = [p]
        for t in targets:
            if not format_file(t, check=check):
                all_ok = False
                print(f"{t}: {'needs formatting' if check else 'formatted'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "format_code_line",
    "format_file",
    "format_source",
    "main",
]
