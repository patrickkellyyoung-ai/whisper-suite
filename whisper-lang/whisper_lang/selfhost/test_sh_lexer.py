"""Cross-check self-hosted token metadata against the canonical Whisper lexer."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import KEYWORDS, TWO_CHAR_OPS, tokenize
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture(scope="module")
def selfhost_tokens():
    source = Path(__file__).with_name("tokens.wh").read_text(encoding="utf-8")
    _, _, exports = run_whisper_program(source, source_path=Path(__file__).with_name("tokens.wh"),
                                        call_main=False)
    return exports


CORPUS = (
    "fn greet(name):\n    return 'héllo ' + name\n",
    "let caf\u00e9 = 12_345.67\r\nif caf\u00e9 >= 1:\n    print(caf\u00e9)\n",
    "import pkg.mod as alias\nfrom .core import Item as Renamed\n",
    "values = [1, 2, 3]\nwhile values[0] != 0:\n    values[0] -= 1\n",
    "x = left ** 2 // 3 # comment with -> and keywords\n",
)


@pytest.mark.parametrize("source", CORPUS)
def test_selfhost_vocabulary_and_spans_match_python_lexer(selfhost_tokens, source):
    assert set(selfhost_tokens["Keywords"]) == KEYWORDS
    assert set(selfhost_tokens["TwoCharOperators"]) == TWO_CHAR_OPS
    canonical = tokenize(source)
    for token in canonical:
        span = selfhost_tokens["span_at"](source, token.span.start, token.span.end)
        assert (span.start, span.end, span.line, span.col) == (
            token.span.start, token.span.end, token.span.line, token.span.col
        )
        if token.kind not in {"INDENT", "DEDENT", "NEWLINE", "EOF"}:
            rebuilt = selfhost_tokens["token_at"](source, token.kind,
                                                  token.span.start, token.span.end)
            assert (rebuilt.kind, rebuilt.lexeme) == (token.kind, token.lexeme)
        byte_start, byte_end = selfhost_tokens["utf8_bounds"](source, span)
        assert source.encode("utf-8")[byte_start:byte_end].decode("utf-8") == source[token.span.start:token.span.end]


def test_multiline_indent_and_dedent_locations_match(selfhost_tokens):
    source = "fn outer():\n    if true:\n        return 1\n    return 0\n"
    for token in tokenize(source):
        span = selfhost_tokens["span_at"](source, token.span.start, token.span.end)
        assert (span.line, span.col) == (token.span.line, token.span.col)
    kinds = [token.kind for token in tokenize(source)]
    assert kinds.count("INDENT") == 2 and kinds.count("DEDENT") == 2


def test_utf8_offsets_are_bytes_while_lexer_spans_are_codepoints(selfhost_tokens):
    source = "let λ = 'é🙂'\n"
    token = next(token for token in tokenize(source) if token.lexeme == "λ")
    span = selfhost_tokens["span_at"](source, token.span.start, token.span.end)
    begin, end = selfhost_tokens["utf8_bounds"](source, span)
    assert source.encode("utf-8")[begin:end].decode("utf-8") == "λ"
    assert end - begin == len("λ".encode("utf-8"))


def test_invalid_spans_and_false_eof_are_rejected(selfhost_tokens):
    with pytest.raises(ValueError, match="outside the input"):
        selfhost_tokens["span_at"]("abc", 1, 4)
    with pytest.raises(ValueError, match="EOF must be an empty span"):
        selfhost_tokens["token_at"]("abc", "EOF", 2, 2)
    with pytest.raises(ValueError, match="reverse order"):
        selfhost_tokens["join_spans"](selfhost_tokens["span_at"]("abc", 1, 2),
                                      selfhost_tokens["span_at"]("abc", 0, 1))


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2_062_SELFHOST_LEXER_PARITY_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
