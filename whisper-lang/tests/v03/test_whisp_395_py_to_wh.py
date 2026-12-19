"""WHISP-395 semantic round-trip corpus for Python-to-Whisper translation."""
from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.py_to_wh import TranslationError, translate_source
from whisper_lang.vm.full_runtime import run_whisper_program


def _outputs_match(python_source: str) -> str:
    translated = translate_source(python_source, filename="roundtrip.py")
    py_stdout = io.StringIO()
    with contextlib.redirect_stdout(py_stdout):
        exec(compile(python_source, "roundtrip.py", "exec"), {"__name__": "__main__"})
    _value, whisper_lines, _env = run_whisper_program(translated, call_main=False, capture_stdout=True)
    expected = py_stdout.getvalue().splitlines()
    assert whisper_lines == expected, f"translated source:\n{translated}\nPython={expected!r}, Whisper={whisper_lines!r}"
    return translated


def test_arithmetic_boolean_branches_and_fstrings_preserve_output():
    translated = _outputs_match('''x = 7
y = 5
if x > y and y != 0:
    print(f"difference={x - y}")
else:
    print("no difference")
''')
    assert "elif" not in translated and "if" in translated


def test_typed_functions_range_loops_and_augmented_assignment_preserve_output():
    translated = _outputs_match('''def total(start: int, stop: int) -> int:
    answer = 0
    for value in range(start, stop):
        answer += value
    return answer

print(total(1, 8))
''')
    assert "fn total(start: i64, stop: i64) -> i64:" in translated
    assert "for value in range(start, stop):" in translated


def test_while_loop_and_local_function_state_preserve_output():
    translated = _outputs_match('''def factorial(n: int) -> int:
    answer = 1
    while n > 1:
        answer *= n
        n -= 1
    return answer

print(factorial(6))
''')
    assert "while (n > 1):" in translated


def test_lists_dicts_subscripts_and_chained_elif_preserve_output():
    translated = _outputs_match('''values = [4, 7, 9]
record = {"score": values[1]}
if record["score"] > 8:
    print("high")
elif record["score"] > 6:
    print("middle")
else:
    print("low")
''')
    assert "elif" in translated and "record['score']" in translated


def test_unsupported_python_never_silently_changes_meaning():
    with pytest.raises(TranslationError, match="tuple literals are not supported"):
        translate_source("pair = (1, 2)\n")
    with pytest.raises(TranslationError, match="variadic, keyword-only"):
        translate_source("def f(*args):\n    return len(args)\n")


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP395_TRANSLATOR_ROUNDTRIP_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
