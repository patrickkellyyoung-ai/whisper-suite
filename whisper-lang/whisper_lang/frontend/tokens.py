"""Token definitions, keywords, and Unicode identifier rules for Whisper (.wh)."""
from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from enum import Enum, auto


class TokenKind(Enum):
    # Literals & identifiers
    IDENT = auto()
    INT = auto()
    FLOAT = auto()
    STRING = auto()
    BOOL = auto()

    # Keywords
    LET = auto()
    VAR = auto()
    FUN = auto()
    TYPE = auto()
    ENUM = auto()
    TRAIT = auto()
    IMPL = auto()
    MATCH = auto()
    ASYNC = auto()
    AWAIT = auto()
    PYIMPORT = auto()
    IMPORT = auto()
    FROM = auto()
    AS = auto()
    PUB = auto()
    IF = auto()
    ELIF = auto()
    ELSE = auto()
    FOR = auto()
    IN = auto()
    WHILE = auto()
    RETURN = auto()
    BREAK = auto()
    CONTINUE = auto()
    TRUE = auto()
    FALSE = auto()
    NONE = auto()
    AND = auto()
    OR = auto()
    NOT = auto()

    # Structure & operators
    NEWLINE = auto()
    INDENT = auto()
    DEDENT = auto()
    EOF = auto()
    PIPE = auto()
    OPT_CHAIN = auto()
    ARROW = auto()
    OP = auto()
    PUNCT = auto()


KEYWORDS: dict[str, TokenKind] = {
    "let": TokenKind.LET,
    "var": TokenKind.VAR,
    "fun": TokenKind.FUN,
    "type": TokenKind.TYPE,
    "enum": TokenKind.ENUM,
    "trait": TokenKind.TRAIT,
    "impl": TokenKind.IMPL,
    "match": TokenKind.MATCH,
    "async": TokenKind.ASYNC,
    "await": TokenKind.AWAIT,
    "pyimport": TokenKind.PYIMPORT,
    "import": TokenKind.IMPORT,
    "from": TokenKind.FROM,
    "as": TokenKind.AS,
    "pub": TokenKind.PUB,
    "if": TokenKind.IF,
    "elif": TokenKind.ELIF,
    "else": TokenKind.ELSE,
    "for": TokenKind.FOR,
    "in": TokenKind.IN,
    "while": TokenKind.WHILE,
    "return": TokenKind.RETURN,
    "break": TokenKind.BREAK,
    "continue": TokenKind.CONTINUE,
    "true": TokenKind.TRUE,
    "false": TokenKind.FALSE,
    "none": TokenKind.NONE,
    "and": TokenKind.AND,
    "or": TokenKind.OR,
    "not": TokenKind.NOT,
}


@dataclass(frozen=True)
class Token:
    """Single lexical token with 1-based line/column span."""

    kind: TokenKind
    lexeme: str
    line: int
    col: int


def is_ident_start(ch: str) -> bool:
    """Return True if ch can start a Whisper identifier (ASCII/Unicode letter or '_')."""
    if not ch:
        return False
    if ch == "_":
        return True
    return unicodedata.category(ch).startswith("L")


def is_ident_continue(ch: str) -> bool:
    """Return True if ch can continue a Whisper identifier."""
    if not ch:
        return False
    if is_ident_start(ch):
        return True
    cat = unicodedata.category(ch)
    return cat in ("Nd", "Mn", "Mc", "Pc")


def classify_identifier(text: str) -> TokenKind:
    """Return keyword TokenKind if text is a reserved keyword, else TokenKind.IDENT."""
    return KEYWORDS.get(text, TokenKind.IDENT)


def main() -> int:
    for kw, kind in KEYWORDS.items():
        assert classify_identifier(kw) == kind
    assert classify_identifier("my_var") == TokenKind.IDENT
    assert is_ident_start("α") and is_ident_continue("1") and not is_ident_start("1")
    print("WHISP_007_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
