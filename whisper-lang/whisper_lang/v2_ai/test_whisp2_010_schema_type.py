import pytest
from jsonschema import Draft202012Validator

from whisper_lang.v2_ai.schema_type import SchemaTypeError, compile_schema


def test_nested_output_is_strict_and_nullable_keys_stay_required():
    source = """
schema Answer { text: str, citations: list[Citation], confidence: float? }
schema Citation:
    url: str
    rank: int
"""
    schema = compile_schema(source, "Answer")
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    valid = {"text": "OK", "citations": [{"url": "/doc", "rank": 1}], "confidence": None}
    assert validator.is_valid(valid)
    assert validator.is_valid({**valid, "confidence": 0.8})
    assert not validator.is_valid({"text": "OK", "citations": []})
    assert not validator.is_valid({**valid, "citations": [{"url": "/doc", "rank": "1"}]})
    assert not validator.is_valid({**valid, "citations": [{"url": "/doc", "rank": 1, "extra": 0}]})
    assert not validator.is_valid({**valid, "extra": True})


def test_recursive_schema_uses_resolvable_local_refs():
    source = "schema Node { value: int, children: list[Node] } schema Unused { s: str }"
    schema = compile_schema(source, "Node")
    assert set(schema["$defs"]) == {"Node"}
    validator = Draft202012Validator(schema)
    assert validator.is_valid({"value": 1, "children": [{"value": 2, "children": []}]})
    assert not validator.is_valid({"value": 1, "children": [{"value": "2", "children": []}]})


@pytest.mark.parametrize(("source", "message", "position"), [
    ("schema X { a: int, a: str }", "Duplicate schema field", (1, 20)),
    ("schema X:\n    a: list[Missing]\n", "Unsupported schema field type", (2, 5)),
    ("schema X { a }", "requires a type", (1, 12)),
    ("schema X { a: int }\nschema X { a: str }", "Duplicate or reserved schema name", (2, 1)),
])
def test_source_errors_keep_canonical_spans(source, message, position):
    with pytest.raises(SchemaTypeError, match=message) as error:
        compile_schema(source, "X")
    assert (error.value.span.line, error.value.span.col) == position
