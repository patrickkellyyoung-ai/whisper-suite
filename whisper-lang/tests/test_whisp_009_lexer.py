"""Tests for WHISP-009 (whisper_lang/frontend/lexer.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.frontend.lexer import LexerError, tokenize


def test_nested_blocks_and_inconsistent_indentation() -> None:
    src = (
        "fn add(a, b):\n"
        "    if a > 0:\n"
        "        return a + b\n"
        "    return b\n"
    )
    toks = tokenize(src)
    kinds = [t.kind for t in toks]
    assert kinds.count("INDENT") == 2
    assert kinds.count("DEDENT") == 2
    assert kinds[-1] == "EOF"

    # Inconsistent dedent must raise LexerError
    bad_src = (
        "fn f():\n"
        "    let x = 1\n"
        "  let y = 2\n"
    )
    try:
        tokenize(bad_src)
        raise AssertionError("Expected LexerError for inconsistent dedent")
    except LexerError as exc:
        assert exc.line == 3


if __name__ == "__main__":
    test_nested_blocks_and_inconsistent_indentation()
    print("WHISP-009 PASS: Whisper lexer INDENT/DEDENT and error reporting verified")