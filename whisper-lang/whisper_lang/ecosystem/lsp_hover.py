"""LSP v2 hover: types, docs and tensor-shape tooltips for Whisper Lang (WHISP2-117).

hover(source, line, character) answers an LSP textDocument/hover request (0-based
position). It works on the real Whisper frontend lexer, so positions and tokens match
what the compiler sees.

What it reports for the identifier or keyword under the cursor:
  * a declared function: its signature (parameter and return types) and the `#`/`//`
    comment block directly above it as documentation;
  * a builtin type (Int, Float, Bool, String, Tensor): a short description;
  * a keyword: a short description;
  * a Tensor annotation such as `Tensor[2, 3]`: the shape, rank and element count.

Returns None where there is nothing to show (whitespace, unknown names).

Deliverable: whisper_lang/ecosystem/lsp_hover.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from whisper_lang.frontend.lexer import LexerError, Token, tokenize  # noqa: E402

BUILTIN_TYPES = {
    "Int": "Int: a 64-bit signed integer.",
    "Float": "Float: a 64-bit floating-point number.",
    "Bool": "Bool: `true` or `false`.",
    "String": "String: UTF-8 text.",
    "Tensor": "Tensor[d0, d1, ...]: a dense tensor with a fixed shape.",
}

KEYWORD_DOCS = {
    "fn": "Declares a function.",
    "let": "Binds a value to a name.",
    "return": "Returns a value from the enclosing function.",
    "if": "Conditional branch.",
    "while": "Loops while the condition holds.",
}


class HoverError(ValueError):
    """The requested position is outside the document."""


def _doc_above(lines: list[str], fn_line1: int) -> str:
    """Comment block directly above a declaration (1-based line number)."""
    out: list[str] = []
    i = fn_line1 - 2  # index of the line above
    while i >= 0:
        s = lines[i].strip()
        if s.startswith("#"):
            out.append(s.lstrip("#").strip())
        elif s.startswith("//"):
            out.append(s[2:].strip())
        else:
            break
        i -= 1
    return " ".join(reversed(out))


def _signature(tokens: list[Token], fn_index: int) -> str:
    """Signature from `fn` to the body colon. Parameter colons sit inside brackets (depth > 0),
    so the first colon at depth 0 is the one that opens the body."""
    parts: list[str] = []
    depth = 0
    j = fn_index
    while j < len(tokens):
        t = tokens[j]
        if t.kind in ("NEWLINE", "INDENT", "DEDENT", "EOF"):
            break
        if t.lexeme == ":" and depth == 0:
            break
        if t.lexeme in "([":
            depth += 1
        elif t.lexeme in ")]":
            depth -= 1
        parts.append(t.lexeme)
        j += 1
    # No space before ( [ ) ] , : and none after ( [ ; everything else is space-separated.
    tight_before = {"(", "[", ")", "]", ",", ":"}
    tight_after = {"(", "["}
    out = ""
    prev = ""
    for p in parts:
        if out and p not in tight_before and prev not in tight_after:
            out += " "
        out += p
        prev = p
    return out


def _tensor_shape(tokens: list[Token], index: int) -> Optional[tuple[list[str], str]]:
    """If tokens[index] is `Tensor` followed by `[dims]`, return (dims, token-range text)."""
    if tokens[index].lexeme != "Tensor" or index + 1 >= len(tokens) or tokens[index + 1].lexeme != "[":
        return None
    dims: list[str] = []
    j = index + 2
    expect_dim = True
    while j < len(tokens) and tokens[j].lexeme != "]":
        t = tokens[j]
        if t.lexeme == ",":
            if expect_dim:
                return None
            expect_dim = True
        else:
            if not expect_dim:
                return None
            dims.append(t.lexeme)
            expect_dim = False
        j += 1
    if j >= len(tokens) or expect_dim and dims:
        return None
    return dims, "Tensor[" + ", ".join(dims) + "]"


def _shape_doc(dims: list[str]) -> str:
    if not dims:
        return "Tensor[]: a scalar tensor (rank 0, 1 element)."
    rank = len(dims)
    if all(d.isdigit() for d in dims):
        elems = 1
        for d in dims:
            elems *= int(d)
        return f"Shape ({', '.join(dims)}): rank {rank}, {elems} element{'s' if elems != 1 else ''}."
    return f"Shape ({', '.join(dims)}): rank {rank}; symbolic dimensions resolved at use site."


def hover(source: str, line: int, character: int) -> Optional[dict]:
    """LSP hover for a 0-based (line, character). Returns None when nothing applies."""
    lines = source.splitlines()
    if line < 0 or line >= max(1, len(lines)) or character < 0:
        raise HoverError(f"position ({line}, {character}) is outside the document")
    try:
        tokens = tokenize(source)
    except LexerError as exc:
        raise HoverError(f"document does not lex: {exc}") from exc
    idx = None
    for i, t in enumerate(tokens):
        sp = t.span
        if sp.line == line + 1 and sp.col <= character + 1 < sp.col + (sp.end - sp.start):
            idx = i
            break
    if idx is None:
        return None
    tok = tokens[idx]

    # Tensor shape annotation takes priority over the bare name.
    shape = _tensor_shape(tokens, idx)
    if shape is not None:
        dims, label = shape
        return {"contents": f"```whisper\n{label}\n```\n\n{_shape_doc(dims)}", "kind": "tensor-shape"}

    if tok.kind == "KEYWORD" and tok.lexeme in KEYWORD_DOCS:
        return {"contents": f"```whisper\n{tok.lexeme}\n```\n\n{KEYWORD_DOCS[tok.lexeme]}", "kind": "keyword"}

    if tok.lexeme in BUILTIN_TYPES:
        return {"contents": BUILTIN_TYPES[tok.lexeme], "kind": "type"}

    # A declared function: find `fn <name>` and show its signature plus docs above it.
    for i, t in enumerate(tokens):
        if t.lexeme == "fn" and i + 1 < len(tokens) and tokens[i + 1].lexeme == tok.lexeme and tok.kind == "IDENT":
            sig = _signature(tokens, i)
            doc = _doc_above(lines, t.span.line)
            body = f"```whisper\n{sig}\n```"
            if doc:
                body += f"\n\n{doc}"
            return {"contents": body, "kind": "function"}
    return None


def _self_check() -> int:
    src = "fn main():\n    return true\n"
    res = hover(src, 0, 4)
    assert res is not None and "fn main()" in res["contents"], res
    src2 = "fn add(a: Int, b: Int) -> Int:\n    return a + b\n"
    res2 = hover(src2, 0, 4)
    assert res2 is not None and "fn add(a: Int, b: Int) -> Int" in res2["contents"], res2
    print("LSP_HOVER_SELFTEST: PASS")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    return _self_check()


if __name__ == "__main__":
    sys.exit(main())
