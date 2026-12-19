"""WHISP-380 Python-to-Whisper translation and CLI execution tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.py_to_wh import TranslationError, translate_file, translate_source
from whisper_lang.vm.full_runtime import run_whisper_program


def test_functions_loops_branches_and_expressions_translate_and_execute():
    py = '''def total(nums: list[int]) -> int:
    result = 0
    for number in nums:
        result += number
    if result > 5:
        return result
    else:
        return 0

print(total([2, 3, 4]))
print(f"literal {{brace}} value {2 + 3}")
'''
    wh = translate_source(py)
    assert "fn total(nums: List<i64>) -> i64:" in wh
    assert "for number in nums:" in wh and "if (result > 5):" in wh
    _ret, printed, _env = run_whisper_program(wh, call_main=False, capture_stdout=True)
    assert printed == ["9", "literal {brace} value 5"]


def test_cli_writes_requested_output_and_default_output():
    workspace = ROOT / "tests" / "v03" / "_whisp380_cli"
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


def test_unsupported_constructs_and_invalid_python_fail_with_line_numbers():
    with pytest.raises(TranslationError, match="line 1: unsupported Python statement ClassDef"):
        translate_source("class Example:\n    pass\n")
    with pytest.raises(TranslationError, match="line 2: tuple literals"):
        translate_source("value = 1\npair = (1, 2)\n")
    with pytest.raises(TranslationError, match="line 1:"):
        translate_source("def broken(:\n")


def test_cli_entrypoint_is_registered_and_reports_translation():
    from whisper_lang.cli.main import main
    workspace = ROOT / "tests" / "v03" / "_whisp380_cli"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "hello.py"
    target = workspace / "hello.wh"
    source.write_text('print("hello")\n', encoding="utf-8")
    try:
        assert main(["translate", str(source), "-o", str(target)]) == 0
        assert target.read_text(encoding="utf-8") == "print('hello')\n"
    finally:
        source.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP380_PYTHON_TRANSLATOR_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
