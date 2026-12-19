"""WHISP-421 Python-callable Whisper functions, values, and module graph tests."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.wh_from_py import installed


def test_python_calls_exported_whisper_functions_with_python_values():
    workspace = ROOT / "tests" / "v03" / "_whisp421_roundtrip"
    workspace.mkdir(parents=True, exist_ok=True)
    module_file = workspace / "whisp421_api.wh"
    module_file.write_text('''pub fn echo(value: String) -> String:
    return value

fn total(values: List<i64>) -> i64:
    let result = 0
    for value in values:
        result += value
    return result

struct Point:
    x: i64
    y: i64
''', encoding="utf-8")
    name = "whisp421_api"
    sys.path.insert(0, str(workspace))
    try:
        with installed():
            importlib.invalidate_caches()
            api = importlib.import_module(name)
            assert api.echo("hello from Python") == "hello from Python"
            assert api.total([3, 4, 5]) == 12
            point = api.Point(x=6, y=8)
            assert point.to_dict() == {"x": 6, "y": 8}
            assert importlib.import_module(name) is api
    finally:
        sys.modules.pop(name, None)
        sys.path.remove(str(workspace))
        module_file.unlink(missing_ok=True)
        workspace.rmdir()


def test_python_imported_whisper_module_can_call_a_local_whisper_dependency():
    workspace = ROOT / "tests" / "v03" / "_whisp421_roundtrip"
    workspace.mkdir(parents=True, exist_ok=True)
    helper = workspace / "helper.wh"
    consumer = workspace / "whisp421_consumer.wh"
    helper.write_text("fn increment(value: i64) -> i64:\n    return value + 1\n", encoding="utf-8")
    consumer.write_text("import helper\nfn run(value: i64) -> i64:\n    return helper.increment(value)\n", encoding="utf-8")
    name = "whisp421_consumer"
    sys.path.insert(0, str(workspace))
    try:
        with installed():
            importlib.invalidate_caches()
            module = importlib.import_module(name)
            assert module.run(41) == 42
    finally:
        sys.modules.pop(name, None)
        sys.path.remove(str(workspace))
        helper.unlink(missing_ok=True)
        consumer.unlink(missing_ok=True)
        workspace.rmdir()


def test_python_observes_runtime_exceptions_from_exported_whisper_functions():
    workspace = ROOT / "tests" / "v03" / "_whisp421_roundtrip"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "whisp421_error.wh"
    source.write_text("fn divide(a: i64, b: i64) -> i64:\n    return a / b\n", encoding="utf-8")
    name = "whisp421_error"
    sys.path.insert(0, str(workspace))
    try:
        with installed():
            importlib.invalidate_caches()
            module = importlib.import_module(name)
            assert module.divide(9, 3) == 3.0
            with pytest.raises(ZeroDivisionError):
                module.divide(1, 0)
    finally:
        sys.modules.pop(name, None)
        sys.path.remove(str(workspace))
        source.unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP421_WH_FROM_PY_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
