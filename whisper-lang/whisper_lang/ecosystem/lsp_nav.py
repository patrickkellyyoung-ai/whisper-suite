"""goto-definition and find-references for `.wh` source (WHISP2-116-R2).

Standalone and LSP-shaped: positions are 0-based (line, character) as LSP uses,
and results are plain dicts matching the LSP Location and Range shapes, ready to
return from a JSON-RPC handler.

Model, stated plainly:
  * A definition is the name after `fn` or `let` (`fn name`, `let name`).
  * goto_definition picks the nearest definition of the name at or above the cursor
    line; if none is above, it takes the first definition in the file.
  * find_references returns every identifier token with the same name outside
    comments and string literals, optionally including the declaration itself.
  * Tokens after a `.` are treated as member access, not references to a local.
  * Keywords and builtins are never navigated.
  * This is a lexical model, not a type-checked one: shadowing across functions is
    resolved by line order, which is the rule the tests pin down.

Run `python -I ecosystem\\lsp_nav.py` for the self-check, which prints WHISP2_116_OK.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Optional

PASS_TOKEN = "WHISP2_116_OK"
KEYWORDS = frozenset({
    "fn", "let", "if", "elif", "else", "while", "for", "in", "return", "assert",
    "pyimport", "import", "from", "true", "false", "None", "and", "or", "not",
    "print", "int", "float", "str", "bool",
})
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class LspNavError(ValueError):
    """Raised for positions outside the document."""


@dataclass(frozen=True)
class Token:
    name: str
    line: int          # 0-based
    start: int         # 0-based character
    prev: str          # previous non-space character on the same line ("" at start)


def _tokens(source: str) -> list[Token]:
    """Identifier tokens outside comments and string literals, with their positions."""
    tokens = []
    for line_no, raw in enumerate(source.splitlines()):
        code = []
        in_string = False
        quote = ""
        i = 0
        while i < len(raw):
            ch = raw[i]
            if in_string:
                if ch == "\\":
                    code.append("  ")
                    i += 2
                    continue
                if ch == quote:
                    in_string = False
                code.append(" ")
            elif ch in ("\"", "'"):
                in_string = True
                quote = ch
                code.append(" ")
            elif ch == "#":
                break
            else:
                code.append(ch)
            i += 1
        text = "".join(code)
        for match in _IDENT.finditer(text):
            before = text[: match.start()].rstrip()
            prev = before[-1] if before else ""
            tokens.append(Token(match.group(0), line_no, match.start(), prev))
    return tokens


def _is_name_after(tokens: list[Token], index: int, keyword: str) -> bool:
    """True when token `index` is the name right after `keyword` on the same line."""
    if index == 0:
        return False
    previous = tokens[index - 1]
    return previous.name == keyword and previous.line == tokens[index].line


def _definitions(tokens: list[Token]) -> dict[str, list[Token]]:
    found: dict[str, list[Token]] = {}
    for index, token in enumerate(tokens):
        if token.name in KEYWORDS:
            continue
        if _is_name_after(tokens, index, "fn") or _is_name_after(tokens, index, "let"):
            found.setdefault(token.name, []).append(token)
    return found


def _identifier_at(tokens: list[Token], line: int, character: int) -> Optional[Token]:
    for token in tokens:
        if token.line == line and token.start <= character < token.start + len(token.name):
            return token
    return None


def _check_position(source: str, line: int, character: int) -> None:
    lines = source.splitlines()
    if line < 0 or line >= max(len(lines), 1):
        raise LspNavError(f"line {line} is outside the document")
    if character < 0 or character > len(lines[line] if lines else ""):
        raise LspNavError(f"character {character} is outside line {line}")


def _range(token: Token) -> dict:
    return {
        "start": {"line": token.line, "character": token.start},
        "end": {"line": token.line, "character": token.start + len(token.name)},
    }


def _resolve(definitions: list[Token], line: int) -> Optional[Token]:
    """The single definition a use on `line` binds to: nearest at or above it, else the first."""
    if not definitions:
        return None
    above = [d for d in definitions if d.line <= line]
    return above[-1] if above else definitions[0]


def goto_definition(source: str, line: int, character: int, uri: str = "file:///doc.wh") -> Optional[dict]:
    """LSP Location of the definition for the identifier at (line, character), or None."""
    _check_position(source, line, character)
    tokens = _tokens(source)
    target = _identifier_at(tokens, line, character)
    if target is None or target.name in KEYWORDS or target.prev == ".":
        return None
    chosen = _resolve(_definitions(tokens).get(target.name, []), line)
    if chosen is None:
        return None
    return {"uri": uri, "range": _range(chosen)}


def find_references(source: str, line: int, character: int, include_declaration: bool = True,
                    uri: str = "file:///doc.wh") -> list[dict]:
    """LSP Locations of every reference to the identifier at (line, character)."""
    _check_position(source, line, character)
    tokens = _tokens(source)
    target = _identifier_at(tokens, line, character)
    if target is None or target.name in KEYWORDS or target.prev == ".":
        return []
    definitions = _definitions(tokens).get(target.name, [])
    binding = _resolve(definitions, target.line)
    declarations = {(d.line, d.start) for d in definitions}
    results = []
    for token in tokens:
        if token.name != target.name or token.prev == ".":
            continue
        if _resolve(definitions, token.line) != binding:
            continue
        if (token.line, token.start) in declarations and not include_declaration:
            continue
        results.append({"uri": uri, "range": _range(token)})
    return results


def _self_check() -> None:
    source = (
        "fn square(n) -> i64:\n"          # line 0
        "    let total = n * n\n"         # line 1
        "    return total\n"              # line 2
        "\n"                              # line 3
        "fn main() -> i64:\n"             # line 4
        "    let total = square(3)\n"     # line 5
        "    # total in a comment\n"      # line 6
        "    print(\"total\")\n"          # line 7
        "    return total\n"              # line 8
    )
    found = goto_definition(source, 8, 12)
    assert found["range"]["start"] == {"line": 5, "character": 8}, found   # nearest `let total` above
    found = goto_definition(source, 2, 12)
    assert found["range"]["start"] == {"line": 1, "character": 8}, found
    refs = find_references(source, 1, 9, include_declaration=False)
    assert [r["range"]["start"]["line"] for r in refs] == [2], refs
    assert goto_definition(source, 5, 18) == {"uri": "file:///doc.wh", "range": {
        "start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 9}}}
    assert find_references(source, 0, 4) and all(r["range"]["start"]["line"] != 6 for r in find_references(source, 0, 4))
    print(PASS_TOKEN + ": .wh goto-definition and find-references agree with the lexical model")


def main(argv: Optional[list[str]] = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        _self_check()
        return 0
    raise SystemExit("usage: lsp_nav.py")


if __name__ == "__main__":
    raise SystemExit(main())
