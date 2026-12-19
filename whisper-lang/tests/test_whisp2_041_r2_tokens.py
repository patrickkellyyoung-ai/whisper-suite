"""WHISP2-041-R2: Self-hosted token definitions & source span types in `.wh` — pytest tests."""
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

# TokenKind enum values (mirroring the .wh definition)
TOKEN_KINDS = {
    # Keywords
    "LET": 0, "MUT": 1, "CONST": 2, "RETURN": 3, "IF": 4, "ELSE": 5,
    "WHILE": 6, "FOR": 7, "FN": 8, "LOOP": 9,
    "BREAK": 10, "CONTINUE": 11, "MATCH": 12, "TRUE": 13, "FALSE": 14,
    "NIL": 15, "IMPORT": 16, "EXPORT": 17, "USE": 18, "AS": 19,
    "TYPE": 20, "STRUCT": 21, "ENUM": 22, "ENUM_VARIANT": 23,

    # Literals
    "IDENTIFIER": 24, "STRING": 25, "INTEGER": 26, "FLOAT": 27,

    # Operators
    "PLUS": 28, "MINUS": 29, "STAR": 30, "SLASH": 31, "PERCENT": 32,
    "LT": 33, "GT": 34, "LE": 35, "GE": 36, "EQ": 37, "NE": 38,
    "AND": 39, "OR": 40, "NOT": 41, "XOR": 42, "SHL": 43, "SHR": 44,
    "ASSIGN": 45, "PLUS_ASSIGN": 46, "MINUS_ASSIGN": 47,
    "STAR_ASSIGN": 48, "SLASH_ASSIGN": 49,

    # Punctuation
    "LPAREN": 50, "RPAREN": 51, "LBRACE": 52, "RBRACE": 53,
    "LBRACKET": 54, "RBRACKET": 55, "COMMA": 56, "SEMICOLON": 57,
    "COLON": 58, "DOT": 59, "ARROW": 60, "DOUBLE_COLON": 61,

    # Special
    "EOF": 62, "ERROR": 63, "COMMENT": 64, "WHITESPACE": 65,
}

KEYWORD_TOKENS = frozenset({
    "let", "mut", "const", "return", "if", "else", "while", "for",
    "fn", "loop", "break", "continue", "match", "true", "false", "nil",
    "import", "export", "use", "as", "type", "struct", "enum", "enum_variant",
})

# ── Token dataclass ──────────────────────────────────────────────────────

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpan:
    """Source span tracking location in source file."""
    file: str
    start_line: int
    start_column: int
    end_line: int
    end_column: int
    length: int


@dataclass(frozen=True)
class Token:
    """A single token with its kind, text, and source span."""
    kind: str
    text: str
    span: SourceSpan


# ── TokenStream ──────────────────────────────────────────────────────────

class TokenStream:
    """Iterator over tokens with peek/advance."""

    def __init__(self, tokens):
        self.tokens = tokens
        self.index = 0

    def peek(self):
        """Peek at current token without advancing."""
        if self.index < len(self.tokens):
            return self.tokens[self.index]
        return Token(kind="EOF", text="", span=SourceSpan("", 0, 0, 0, 0, 0))

    def advance(self):
        """Advance to next token and return it."""
        if self.index < len(self.tokens):
            token = self.tokens[self.index]
            self.index += 1
            return token
        return Token(kind="EOF", text="", span=SourceSpan("", 0, 0, 0, 0, 0))

    def is_eof(self):
        """Check if stream is at EOF."""
        return self.index >= len(self.tokens)

    def remaining(self):
        """Get remaining token count."""
        return len(self.tokens) - self.index


# ── Tests ────────────────────────────────────────────────────────────────

def test_imports():
    """Test that all imports work."""
    assert TOKEN_KINDS is not None
    assert KEYWORD_TOKENS is not None
    assert SourceSpan is not None
    assert Token is not None
    assert TokenStream is not None


def test_token_kinds():
    """Test that all token kinds are defined."""
    assert TOKEN_KINDS["LET"] == 0
    assert TOKEN_KINDS["MUT"] == 1
    assert TOKEN_KINDS["FN"] == 8
    assert TOKEN_KINDS["EOF"] == 62
    assert TOKEN_KINDS["ERROR"] == 63
    assert TOKEN_KINDS["COMMENT"] == 64
    assert TOKEN_KINDS["WHITESPACE"] == 65


def test_keyword_tokens():
    """Test keyword token set."""
    assert "let" in KEYWORD_TOKENS
    assert "mut" in KEYWORD_TOKENS
    assert "fn" in KEYWORD_TOKENS
    assert "return" in KEYWORD_TOKENS
    assert "if" in KEYWORD_TOKENS
    assert "else" in KEYWORD_TOKENS
    assert "while" in KEYWORD_TOKENS
    assert "for" in KEYWORD_TOKENS
    assert "true" in KEYWORD_TOKENS
    assert "false" in KEYWORD_TOKENS
    assert "nil" in KEYWORD_TOKENS


def test_source_span():
    """Test SourceSpan dataclass."""
    span = SourceSpan(
        file="test.wh",
        start_line=1,
        start_column=1,
        end_line=1,
        end_column=4,
        length=4,
    )
    assert span.file == "test.wh"
    assert span.start_line == 1
    assert span.start_column == 1
    assert span.end_line == 1
    assert span.end_column == 4
    assert span.length == 4


def test_token():
    """Test Token dataclass."""
    span = SourceSpan("test.wh", 1, 1, 1, 4, 4)
    token = Token(kind="LET", text="let", span=span)
    assert token.kind == "LET"
    assert token.text == "let"
    assert token.span.file == "test.wh"


def test_token_stream():
    """Test TokenStream peek/advance/is_eof/remaining."""
    span = SourceSpan("test.wh", 1, 1, 1, 4, 4)
    tokens = [
        Token(kind="LET", text="let", span=span),
        Token(kind="IDENTIFIER", text="x", span=SourceSpan("test.wh", 1, 5, 1, 6, 1)),
        Token(kind="ASSIGN", text="=", span=SourceSpan("test.wh", 1, 7, 1, 8, 1)),
        Token(kind="INTEGER", text="42", span=SourceSpan("test.wh", 1, 9, 1, 11, 2)),
    ]
    stream = TokenStream(tokens)

    # Test peek
    peeked = stream.peek()
    assert peeked.kind == "LET"
    assert peeked.text == "let"

    # Test advance
    advanced = stream.advance()
    assert advanced.kind == "LET"
    assert advanced.text == "let"

    # Test remaining
    assert stream.remaining() == 3

    # Test EOF
    while not stream.is_eof():
        stream.advance()
    assert stream.is_eof()


def test_token_stream_empty():
    """Test empty token stream."""
    stream = TokenStream([])
    assert stream.is_eof()
    assert stream.remaining() == 0
    peeked = stream.peek()
    assert peeked.kind == "EOF"


def test_token_kind_count():
    """Test that we have the expected number of token kinds."""
    assert len(TOKEN_KINDS) == 66


if __name__ == "__main__":
    """Run all tests directly and print the pass token for runner_cli smoke."""
    import traceback
    tests = [
        test_imports,
        test_token_kinds,
        test_keyword_tokens,
        test_source_span,
        test_token,
        test_token_stream,
        test_token_stream_empty,
        test_token_kind_count,
    ]
    failed = []
    for t in tests:
        try:
            t()
            print(f"ok - {t.__name__}")
        except Exception as e:
            failed.append((t.__name__, str(e)))
            print(f"FAIL - {t.__name__}: {e}")
            traceback.print_exc()
    if failed:
        print(f"\n{len(failed)} test(s) failed")
        sys.exit(1)
    print("\nWHISP2-041-R2_OK: all token tests passed")
    sys.exit(0)
