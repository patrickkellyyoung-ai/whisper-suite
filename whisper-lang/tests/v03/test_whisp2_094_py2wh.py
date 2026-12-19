"""WHISP2-094 Python-to-Whisper transpiler tests."""
from __future__ import annotations

import io
import contextlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk.py2wh_transpiler import (
    TranslationError,
    translate_source,
    translate_file,
)


def test_functions_loops_and_expressions_translate():
    py = '''def total(nums: list[int]) -> int:
    result = 0
    for number in nums:
        result += number
    if result > 5:
        return result
    else:
        return 0

print(total([2, 3, 4]))
'''
    wh = translate_source(py)
    assert "fn total(nums: List<i64>) -> i64:" in wh
    assert "for number in nums:" in wh
    assert "if (result > 5):" in wh


def test_augmented_assignment_translates():
    py = "x = 1\nx += 2\nprint(x)\n"
    wh = translate_source(py)
    assert "let x = 1" in wh
    assert "x += 2" in wh


def test_while_loop_translates():
    py = '''def factorial(n: int) -> int:
    answer = 1
    while n > 1:
        answer *= n
        n -= 1
    return answer

print(factorial(6))
'''
    wh = translate_source(py)
    assert "fn factorial(n: i64) -> i64:" in wh
    assert "while (n > 1):" in wh


def test_chained_elif_translates():
    py = '''score = 7
if score > 8:
    print("high")
elif score > 6:
    print("middle")
else:
    print("low")
'''
    wh = translate_source(py)
    assert "elif" in wh
    assert "score > 8" in wh


def test_unsupported_constructs_raise_line_aware_errors():
    try:
        translate_source("class Example:\n    pass\n")
    except TranslationError as exc:
        assert "unsupported Python statement ClassDef" in str(exc)
        assert exc.line == 1
    else:
        raise AssertionError("expected TranslationError for class")

    try:
        translate_source("pair = (1, 2)\n")
    except TranslationError as exc:
        assert "tuple literals" in str(exc)
    else:
        raise AssertionError("expected TranslationError for tuple")

    try:
        translate_source("def broken(:")
    except TranslationError as exc:
        assert exc.line == 1
    else:
        raise AssertionError("expected TranslationError for syntax error")


def test_cli_writes_requested_output_and_default_output():
    workspace = ROOT / "tests" / "v03" / "_whisp2_094_cli"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "source.py"
    explicit = workspace / "explicit.wh"
    default = workspace / "source.wh"
    source.write_text("value = 40 + 2\nprint(value)\n", encoding="utf-8")
    try:
        assert translate_file(source, explicit) == explicit
        assert explicit.read_text(encoding="utf-8") == "let value = (40 + 2)\nprint(value)\n"
        assert translate_file(source) == default
        assert default.is_file()
    finally:
        source.unlink(missing_ok=True)
        explicit.unlink(missing_ok=True)
        default.unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    import pytest
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == 0:
        print("WHISP2-094_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
