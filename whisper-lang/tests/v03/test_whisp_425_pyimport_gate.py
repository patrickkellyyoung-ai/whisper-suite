"""WHISP-425 PyImport v2 integration gate against real Python modules."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import WhisperRuntimeError, run_whisper_program


def test_pyimport_module_alias_calls_real_python_package_and_returns_values():
    source = '''pyimport statistics as stats
fn main() -> f64:
    return stats.mean([2, 4, 6, 8])
'''
    value, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert value == 5.0 and printed == []


def test_from_import_exposes_multiple_python_functions():
    source = '''from math import sqrt, floor
fn main() -> i64:
    let root = sqrt(81)
    return floor(root)
'''
    value, _printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert value == 9


def test_json_import_can_exchange_nested_python_values():
    source = '''pyimport json as j
fn main():
    let decoded = j.loads('{"items":[1,2]}')
    print(j.dumps(decoded, sort_keys=True))
'''
    _value, printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert printed == ['{"items": [1, 2]}']


def test_dotted_pyimport_supports_namespaced_modules_and_aliases():
    source = '''pyimport xml.etree.ElementTree as ET
fn main() -> String:
    let element = ET.fromstring("<entry>ready</entry>")
    return element.text
'''
    value, _printed, _env = run_whisper_program(source, call_main=True, capture_stdout=True)
    assert value == "ready"


def test_missing_python_module_fails_with_runtime_diagnostic():
    source = "pyimport whisper_module_that_does_not_exist_425\nfn main():\n    return\n"
    with pytest.raises(WhisperRuntimeError, match="ModuleNotFoundError"):
        run_whisper_program(source, call_main=True, capture_stdout=True)


def main() -> int:
    rc = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if rc == pytest.ExitCode.OK:
        print("WHISP425_PYIMPORT_V2_PASS")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
