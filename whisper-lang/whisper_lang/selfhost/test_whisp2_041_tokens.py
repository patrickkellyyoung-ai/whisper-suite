from pathlib import Path

import pytest

from whisper_lang.frontend.lexer import KEYWORDS, TWO_CHAR_OPS, tokenize
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture(scope="module")
def tokens():
    path = Path(__file__).with_name("tokens.wh")
    _, _, exports = run_whisper_program(path.read_text(encoding="utf-8"), source_path=path, call_main=False)
    return exports


def test_vocabulary_matches_canonical_frontend_and_spans_match_unicode_source(tokens):
    assert set(tokens["Keywords"]) == KEYWORDS and set(tokens["TwoCharOperators"]) == TWO_CHAR_OPS
    source = "let caf\u00e9 = 1\r\nreturn caf\u00e9\n"
    for token in tokenize(source):
        if token.kind in {"IDENT", "KEYWORD", "NUMBER"}:
            expected = token.span
            actual = tokens["token_at"](source, token.kind, expected.start, expected.end)
            assert (actual.kind, actual.lexeme) == (token.kind, token.lexeme)
            assert (actual.span.line, actual.span.col) == (expected.line, expected.col)
            start, end = tokens["utf8_bounds"](source, actual.span)
            assert source.encode("utf-8")[start:end].decode("utf-8") == token.lexeme


def test_bad_offsets_and_false_eof_are_rejected(tokens):
    with pytest.raises(ValueError, match="outside the input"):
        tokens["span_at"]("abc", 1, 4)
    with pytest.raises(ValueError, match="EOF must be an empty span"):
        tokens["token_at"]("abc", "EOF", 2, 2)
    with pytest.raises(ValueError, match="reverse order"):
        tokens["join_spans"](tokens["span_at"]("abc", 1, 2), tokens["span_at"]("abc", 0, 1))
