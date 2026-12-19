"""WHISP-450 schema inference behavior and CLI tests."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.tools.schema_infer import SchemaInferenceError, infer_csv, infer_json, infer_type
from whisper_lang.vm.full_runtime import run_whisper_program


def test_json_nested_records_union_and_optional_fields():
    result = infer_type([
        {"user": {"id": 2, "active": True}, "items": [{"sku": "a"}], "score": 1},
        {"user": {"id": 3, "label": "new"}, "items": [{"sku": "b", "qty": 4}], "score": 1.5},
    ], type_name="Order")
    assert result.type_name == "Order"
    assert result.field_types["user"] == "OrderUser"
    assert "score: Float" in result.source
    assert "label: String?" in result.source and "active: Bool?" in result.source
    assert "List<OrderItemsItem>" in result.source
    _ret, _out, env = run_whisper_program(result.source, call_main=False, capture_stdout=True)
    assert env["Order"].__name__ == "Order"
    assert env["OrderUser"].__name__ == "OrderUser"


def test_json_file_and_scalar_type_choices():
    path = ROOT / "tests" / "v03" / "_whisp450_sample.json"
    path.write_text(json.dumps({"ok": True, "count": 3, "ratio": 2.5, "nothing": None}), encoding="utf-8")
    try:
        result = infer_json(path)
        assert result.field_types == {"ok": "Bool", "count": "Int", "ratio": "Float", "nothing": "Any?"}
    finally:
        path.unlink(missing_ok=True)


def test_csv_quoted_multiline_and_value_inference():
    result = infer_csv('id,active,note,ratio\n1,true,"first, line\nsecond",2.5\n2,false,hello,3\n', type_name="Entry")
    assert result.format == "csv"
    assert result.field_types == {"id": "Int", "active": "Bool", "note": "String", "ratio": "Float"}
    assert "note: String" in result.source


@pytest.mark.parametrize("sample", ["", "[]", "[1, 2]", "NaN"])
def test_json_rejects_unusable_samples(sample):
    with pytest.raises(SchemaInferenceError):
        infer_json(sample)


def test_csv_rejects_normalized_header_collisions():
    with pytest.raises(SchemaInferenceError, match="collide"):
        infer_csv("a-b,a b\n1,2\n")


def test_cli_schema_gen_subcommand_writes_whisper_source():
    from whisper_lang.cli.main import main

    workspace = ROOT / "tests" / "v03" / "_whisp450_cli"
    workspace.mkdir(parents=True, exist_ok=True)
    source = workspace / "sample.csv"
    output = workspace / "generated.wh"
    source.write_text("name,age\nAda,37\n", encoding="utf-8")
    try:
        assert main(["schema-gen", str(source), "--name", "Person", "-o", str(output)]) == 0
        generated = output.read_text(encoding="utf-8")
        assert generated.startswith("type Person:") and "age: Int" in generated
    finally:
        source.unlink(missing_ok=True)
        output.unlink(missing_ok=True)
        workspace.rmdir()


def main() -> int:
    code = pytest.main(["-q", "-p", "no:cacheprovider", str(Path(__file__))])
    if code == 0:
        print("WHISP_450_SCHEMA_INFER_PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
