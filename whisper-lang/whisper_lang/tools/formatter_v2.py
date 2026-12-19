"""WHISP-602: comment-preserving idempotent `whisper fmt` v2 (indent + brace).

Two output styles over the same logical lines:

* ``indent`` (default): 4-space block indentation, ``elif``/``else``
  dedented one level, blank runs collapsed to one, trailing
  whitespace removed, exactly one trailing newline.
* ``brace``: blocks become ``{ ... }`` with the opening brace on the
  opener line and ``} else {`` joined on one line.

Comments are first-class: standalone comments are reindented with
their block and preserved verbatim; inline comments are kept after
exactly two spaces. ``#``/``:`` inside string literals never trigger
comment/opener logic. Formatting is idempotent in both styles
(``format(format(x)) == format(x)``); code text itself is otherwise
untouched — this is a layout formatter, not an expression rewriter.
"""
from __future__ import annotations

from pathlib import Path

_BLOCK_STARTERS = ("fn", "fun", "pub", "async", "type", "struct", "enum",
                   "trait", "impl", "if", "elif", "else", "for", "while",
                   "match", "import", "from", "pyimport", "const")
_DEDENT_FIRST = ("elif", "else")


class FormatError(ValueError):
    pass


def split_code_comment(line: str) -> tuple[str, str]:
    """Split a line into (code, comment) at the first ``#`` outside strings."""
    in_str, quote = False, ""
    i = 0
    while i < len(line):
        ch = line[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                in_str = False
        elif ch in ("\"", "'"):
            in_str, quote = True, ch
        elif ch == "#":
            return line[:i], line[i:]
        i += 1
    return line, ""


def _first_word(code: str) -> str:
    parts = code.strip().split(None, 1)
    return parts[0].rstrip(":") if parts else ""


def _is_opener(code: str, style: str) -> bool:
    stripped = code.strip()
    if style == "brace" and stripped.endswith("{"):
        return True
    return stripped.endswith(":") or _first_word(stripped) in _BLOCK_STARTERS


def _logical_lines(source: str) -> list[tuple[int, str, str]]:
    """(indent_width, code, comment) per line; blanks as (0, '', '')."""
    lines = []
    for raw in source.splitlines():
        expanded = raw.expandtabs(4)
        indent = len(expanded) - len(expanded.lstrip(" "))
        code, comment = split_code_comment(raw)
        code = code.rstrip()
        comment = comment.rstrip()
        if not code.strip() and not comment:
            lines.append((0, "", ""))
        else:
            lines.append((indent, code.strip(), comment))
    return lines


def _render(lines, style: str, indent_size: int) -> str:
    """Render with block levels derived from original indentation.

    ``stack`` holds the original indent of each open block opener;
    a line pops every opener at or below its own indent, so dedents
    in the input are honoured. Brace-style closers (``}``) pop one
    level explicitly, which keeps brace input idempotent.
    """
    unit = " " * indent_size
    out: list[str] = []
    stack: list[int] = []  # original indents of open block openers
    blank_pending = False

    def emit(text: str, at_level: int) -> None:
        nonlocal blank_pending
        if out and blank_pending:
            out.append("")
        blank_pending = False
        out.append(unit * max(0, at_level) + text)

    def with_comment(code_text: str, comment: str) -> str:
        return f"{code_text}  {comment}" if comment else code_text

    for indent, code, comment in _logical_lines(lines):
        if not code and not comment:
            blank_pending = True
            continue
        if not code:  # standalone comment: reindent to the current block
            while stack and indent <= stack[-1]:
                stack.pop()
            emit(comment, len(stack))
            continue
        first = _first_word(code)
        if code.startswith("}"):
            if stack:
                stack.pop()
            rest = code[1:].strip()
            if style == "brace":
                if rest and _is_opener(rest, style):
                    emit(with_comment("} " + _brace_opener(rest), comment),
                         len(stack))
                    stack.append(indent)
                else:
                    emit(with_comment("}", comment), len(stack))
                continue
            # indent style: brace-only lines vanish; '} else {' -> 'else:'
            if not rest:
                continue
            code = _brace_to_indent_opener(rest)
            first = _first_word(code)
            emit(with_comment(code, comment), len(stack))
            if _is_opener(code, style) or first in _DEDENT_FIRST:
                stack.append(indent)
            continue
        before = len(stack)
        while stack and indent <= stack[-1]:
            stack.pop()
        popped = before - len(stack)
        cur = len(stack)
        if style == "brace" and popped:
            # Emit closers for popped blocks (the elif/else join below
            # reopens one of them as '} elif ... {').
            closers = popped - 1 if first in _DEDENT_FIRST else popped
            for lvl in range(cur + closers - 1, cur - 1, -1):
                emit("}", lvl)
        if style == "brace":
            if first in _DEDENT_FIRST and popped:
                # indent-style elif/else closed implicitly by the pop above:
                # cur already points at the parent; join close+open.
                emit(with_comment("} " + _brace_opener(code), comment), cur)
                stack.append(indent)
                continue
            if _is_opener(code, style):
                emit(with_comment(_brace_opener(code), comment), cur)
                stack.append(indent)
            else:
                emit(with_comment(code, comment), cur)
            continue
        emit(with_comment(code, comment), cur)
        if _is_opener(code, style):
            stack.append(indent)
    if style == "brace":
        while stack:
            stack.pop()
            emit("}", len(stack))
    return "\n".join(out) + ("\n" if out else "")


def _brace_to_indent_opener(code: str) -> str:
    stripped = code.rstrip()
    if stripped.endswith("{"):
        return stripped[:-1].rstrip() + ":"
    return stripped


def _brace_opener(code: str) -> str:
    stripped = code.rstrip()
    if stripped.endswith("{"):
        head = stripped[:-1].rstrip()
        return f"{head} {{" if head else "{"
    if stripped.endswith(":"):
        head = stripped[:-1].rstrip()
        return f"{head} {{" if head else "{"
    return stripped


def format_source(source: str, *, style: str = "indent", indent_size: int = 4) -> str:
    """Format Whisper source (idempotent). Styles: ``indent``, ``brace``."""
    if style not in ("indent", "brace"):
        raise FormatError(f"unknown style {style!r}; expected 'indent' or 'brace'")
    if not isinstance(indent_size, int) or isinstance(indent_size, bool) \
            or not (1 <= indent_size <= 8):
        raise FormatError(f"indent_size must be an int in 1..8, got {indent_size!r}")
    if not isinstance(source, str):
        raise FormatError(f"source must be str, got {type(source).__name__}")
    return _render(source, style, indent_size)


def is_formatted(source: str, *, style: str = "indent", indent_size: int = 4) -> bool:
    return format_source(source, style=style, indent_size=indent_size) == source


def format_file(path, *, style: str = "indent", indent_size: int = 4,
                check: bool = False) -> bool:
    """Format a file in place; with ``check=True`` only report (True=clean)."""
    target = Path(path)
    if not target.is_file():
        raise FormatError(f"file not found: {path}")
    original = target.read_text(encoding="utf-8")
    formatted = format_source(original, style=style, indent_size=indent_size)
    if check:
        return formatted == original
    if formatted != original:
        target.write_text(formatted, encoding="utf-8")
    return True


__all__ = [
    "FormatError", "split_code_comment", "format_source", "is_formatted",
    "format_file",
]
