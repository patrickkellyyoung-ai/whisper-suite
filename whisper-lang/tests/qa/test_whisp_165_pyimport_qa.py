"""Real .wh/Python interoperability acceptance tests, without bridge substitutes."""

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from whisper_lang.runtime.pyimport import PyImportBridge, execute_wh_with_pyimport


def test_json_unicode_null_boolean_and_mutable_container_round_trip():
    original = {"message": "caf\u00e9 \U0001f600", "optional": None, "enabled": True,
                "items": [2, 5], "nested": {"value": 17}}
    encoded = json.dumps(original, ensure_ascii=True)
    source = f"""
pyimport json as codec
fn main():
    let data = codec.loads({json.dumps(encoded)})
    data["items"].append(11)
    return codec.loads(codec.dumps(data, ensure_ascii=False))
"""
    expected = {**original, "items": [2, 5, 11]}
    assert execute_wh_with_pyimport(source) == expected
    assert original["items"] == [2, 5]
    print("real .wh JSON round-trip preserved Unicode, null, bool and nested mutation")


def test_dotted_import_alias_default_binding_and_real_module_identity():
    bridge = PyImportBridge()
    module = bridge.pyimport("xml.etree.ElementTree", "xml")
    assert module is importlib.import_module("xml.etree.ElementTree")
    assert bridge.modules["xml"] is module
    assert bridge.pyimport("xml.etree.ElementTree") is module
    assert bridge.modules["ElementTree"] is module
    source = """
pyimport xml.etree.ElementTree as xml
pyimport collections as counts
fn main():
    let element = xml.fromstring("<root><item value='7'>payload</item></root>")
    let counter = counts.Counter(["a", "b", "a", "c", "a", "b"])
    return [element.find("item").text, element.find("item").attrib["value"], counter.most_common(2)]
"""
    assert execute_wh_with_pyimport(source) == ["payload", "7", [("a", 3), ("b", 2)]]


def test_real_python_file_io_keyword_arguments_and_reimported_module(tmp_path):
    filename = tmp_path / "interop data.json"
    value = {"value": 42, "label": "r\u00e9sum\u00e9"}
    payload = json.dumps(value, ensure_ascii=True)
    source = f"""
pyimport pathlib as paths
pyimport json
fn main():
    let target = paths.Path({json.dumps(str(filename))})
    target.write_text({json.dumps(payload)}, encoding="utf-8")
    return json.loads(target.read_text(encoding="utf-8"))
"""
    assert execute_wh_with_pyimport(source) == value
    assert json.loads(filename.read_text(encoding="utf-8")) == value
    reopened = f"""
pyimport pathlib
pyimport json as parser
fn main():
    return parser.loads(pathlib.Path({json.dumps(str(filename))}).read_text(encoding="utf-8"))["value"]
"""
    assert execute_wh_with_pyimport(reopened) == 42
    print("real .wh pathlib write/reopen:", filename.stat().st_size, "bytes")


def test_imports_remain_visible_to_helper_functions_and_alternative_entry():
    source = """
pyimport math as numbers
fn helper():
    return numbers.pow(3, 4)
fn main():
    return helper() + numbers.sqrt(81)
fn alternative():
    return numbers.factorial(6)
"""
    assert execute_wh_with_pyimport(source) == 90
    assert execute_wh_with_pyimport(source, entry="alternative") == 720


def test_missing_module_preserves_python_error_and_does_not_pollute_bridge():
    missing = "whisp_165_nonexistent_python_module"
    bridge = PyImportBridge()
    bridge.pyimport("math", "numbers")
    before = dict(bridge.modules)
    with pytest.raises(ModuleNotFoundError) as error:
        bridge.pyimport(missing, "missing")
    assert error.value.name == missing
    assert bridge.modules == before
    with pytest.raises(ModuleNotFoundError) as executed:
        execute_wh_with_pyimport(f"pyimport {missing}\nfn main():\n    return 1\n")
    assert executed.value.name == missing


@pytest.mark.parametrize(
    ("expression", "exception", "message"),
    [
        ("math.sqrt(-1)", ValueError, "domain"),
        ('math.sqrt("not a number")', TypeError, "real number"),
        ("math.whisp_165_missing_attribute()", AttributeError, "whisp_165_missing_attribute"),
    ],
)
def test_python_call_errors_escape_the_wh_interpreter_unchanged(expression, exception, message):
    source = f"pyimport math\nfn main():\n    return {expression}\n"
    with pytest.raises(exception, match=message):
        execute_wh_with_pyimport(source)


def test_structured_python_exception_keeps_diagnostic_fields():
    source = 'pyimport json\nfn main():\n    return json.loads("{broken")\n'
    with pytest.raises(json.JSONDecodeError) as error:
        execute_wh_with_pyimport(source)
    assert error.value.doc == "{broken"
    assert error.value.lineno == 1 and error.value.colno == 2
    assert error.value.pos == 1


def main():
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP-165 PASS: real .wh module imports, marshaling, file I/O and Python errors")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
