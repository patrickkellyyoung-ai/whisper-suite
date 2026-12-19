"""WHISP-419 compatibility matrix for 20 real Python stdlib modules via pyimport."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program


CASES = [
    ("math", "math.floor(3.7)", "3"),
    ("statistics", "statistics.mean([2, 4, 6])", "4"),
    ("json", "json.loads('{\"x\":1}')[\"x\"]", "1"),
    ("datetime", "datetime.date(2024, 1, 2).isoformat()", "2024-01-02"),
    ("collections", "collections.Counter([\"a\", \"b\", \"a\"])[\"a\"]", "2"),
    ("itertools", "list(itertools.islice(itertools.count(3), 3))", "[3, 4, 5]"),
    ("functools", "functools.reduce(max, [1, 2, 3])", "3"),
    ("operator", "operator.mul(6, 7)", "42"),
    ("re", "re.sub(\"a+\", \"x\", \"caaat\")", "cxt"),
    ("string", "string.capwords(\"hello world\")", "Hello World"),
    ("decimal", "decimal.Decimal(\"1.1\") + decimal.Decimal(\"2.2\")", "3.3"),
    ("fractions", "fractions.Fraction(1, 3) + fractions.Fraction(1, 6)", "1/2"),
    ("pathlib", "str(pathlib.Path(\"folder\") / \"file.txt\")", "folder\\file.txt" if sys.platform == "win32" else "folder/file.txt"),
    ("os.path", "path.basename(\"/a/b.txt\")", "b.txt"),
    ("hashlib", "hashlib.sha256(\"abc\".encode()).hexdigest()", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
    ("base64", "base64.b64encode(\"hello\".encode()).decode()", "aGVsbG8="),
    ("textwrap", "textwrap.indent(\"alpha\", \"-\")", "-alpha"),
    ("time", "time.gmtime(0).tm_year", "1970"),
    ("urllib.parse", "parse.urlparse(\"https://example.com/a\").hostname", "example.com"),
    ("logging", "logging.getLevelName(20)", "INFO"),
]


@pytest.mark.parametrize("module,expression,expected", CASES)
def test_stdlib_module_from_whisper_program(module: str, expression: str, expected: str):
    source = f"pyimport {module} as {module.split('.')[-1]}\nfn main():\n    print({expression})\n"
    _value, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert printed == [expected], f"module={module}; source={source!r}"


def test_from_import_and_missing_module_error_path():
    source = "from math import sqrt\nfn main():\n    print(sqrt(144))\n"
    _value, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert printed == ["12.0"]
    with pytest.raises(WhisperRuntimeError, match="ModuleNotFoundError"):
        run_whisper_program("pyimport whisper_module_missing_419\n", call_main=False, capture_stdout=True)


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP419_STDLIB20_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
