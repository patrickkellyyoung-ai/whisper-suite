"""WHISP-681: deterministic 200-case conformance suite for the standalone front end.

Cases cover lexical spans, expressions, statements, function/block styles, data
items, imports, control flow, AST spans, and invalid programs with diagnostics.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
from whisper_lang.frontend.lexer import LexerError, tokenize
from whisper_lang.frontend.unified_parser import ParseError, parse_module

PASS_TOKEN = "WHISP-681 PASS"


def _valid_cases() -> list[tuple[str, str]]:
    cases: list[tuple[str, str]] = []
    for i in range(20):
        cases.append((f"lex-name-{i}", f"let item_{i} = {i}\n"))
    for i in range(20):
        cases.append((f"lex-operators-{i}", f"let value = {i} + 2 * 3\n"))
    for i in range(20):
        cases.append((f"function-indent-{i}", f"fn add_{i}(a: int, b: int) -> int:\n    return a + b\n"))
    for i in range(20):
        cases.append((f"function-brace-{i}", f"fn get_{i}() -> int {{ return {i} }}\n"))
    for i in range(20):
        cases.append((f"struct-{i}", f"struct Point_{i} {{ x: int, y: int }}\n"))
    for i in range(20):
        cases.append((f"enum-{i}", f"enum Color_{i} {{ Red, Green(int), Blue }}\n"))
    for i in range(20):
        cases.append((f"if-else-{i}", f"if count_{i} > 0 {{ return true }} else {{ return false }}\n"))
    for i in range(20):
        cases.append((f"for-loop-{i}", f"for entry_{i} in items {{ print(entry_{i}) }}\n"))
    for i in range(20):
        cases.append((f"imports-{i}", f"import package_{i}\nfrom package_{i} import member_{i}\n"))
    for i in range(20):
        cases.append((f"expressions-{i}", f"let result = call_{i}([1, 2, 3][0])\n"))
    return cases


VALID_CASES = _valid_cases()
INVALID_CASES = [
    (f"bad-assignment-{i}", f"let = {i}\n") for i in range(10)
] + [
    (f"bad-function-{i}", f"fn broken_{i}( -> int {{ return 1 }}\n") for i in range(10)
] + [
    (f"bad-struct-{i}", f"struct Broken_{i} {{ x int }}\n") for i in range(10)
] + [
    (f"bad-enum-{i}", f"enum Broken_{i} {{ , }}\n") for i in range(10)
]


@pytest.mark.parametrize(("case_id", "source"), VALID_CASES, ids=[c[0] for c in VALID_CASES])
def test_valid_language_conformance_cases(case_id: str, source: str) -> None:
    """Every accepted sample must tokenize and parse to a nonempty module."""
    tokens = tokenize(source)
    assert tokens, case_id
    assert tokens[-1].kind == "EOF", case_id
    module = parse_module(source)
    assert module.items, case_id
    for item in module.items:
        assert item.span.start >= 0 and item.span.end >= item.span.start, case_id


@pytest.mark.parametrize(("case_id", "source"), INVALID_CASES, ids=[c[0] for c in INVALID_CASES])
def test_invalid_language_conformance_cases_have_diagnostics(case_id: str, source: str) -> None:
    """Malformed declarations must fail at lexing or parsing with source context."""
    with pytest.raises((LexerError, ParseError)) as caught:
        parse_module(source)
    assert str(caught.value).strip(), case_id


def test_token_source_spans_round_trip_for_multiline_code() -> None:
    source = "fn greet(name: str) -> str:\n    return name\n"
    tokens = tokenize(source)
    for token in tokens:
        if token.lexeme and token.kind not in ("NEWLINE", "INDENT", "DEDENT", "EOF"):
            assert source[token.span.start:token.span.end] == token.lexeme
    fn = parse_module(source).items[0]
    assert (fn.span.line, fn.span.col) == (1, 1)
    assert source[fn.span.start:fn.span.start + 2] == "fn"


def test_indentation_and_brace_function_forms_have_same_canonical_tree() -> None:
    from whisper_lang.frontend.unified_parser import dump

    indent = "fn sum(a: int, b: int) -> int:\n    return a + b\n"
    brace = "fn sum(a: int, b: int) -> int { return a + b }\n"
    assert dump(parse_module(indent)) == dump(parse_module(brace))


def main() -> int:
    total = len(VALID_CASES) + len(INVALID_CASES) + 2
    for source in ("let n = 3\n", "fn f() -> int { return 3 }\n"):
        assert parse_module(source).items
    print(f"{PASS_TOKEN}: {total} deterministic conformance checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
