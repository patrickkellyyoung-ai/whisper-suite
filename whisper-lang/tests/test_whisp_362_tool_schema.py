"""Tests for the Whisper ``fun`` -> JSON Schema tool generator (WHISP-362)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.ai.tool_schema import (  # noqa: E402
    PASS_TOKEN,
    FunctionSignature,
    Param,
    SchemaError,
    from_callable,
    generate_tools,
    parse_signatures,
    to_anthropic_tool,
    to_openai_tool,
    tools_from_file,
    type_schema,
    validate_arguments,
)

SAMPLE = """\
# Add two integers and return the sum
fun add(a: Int, b: Int = 1) -> Int:
    return a + b

# Search notes by phrase
# query: words to look for
# limit: maximum hits to return
fun search(query: String, limit: Int = 10, tags: List<String> = []) -> List<String>:
    return []

fun _internal_helper(secret: String):
    return secret
"""


# ------------------------------------------------------------------ parsing
def test_parses_all_public_declarations():
    sigs = parse_signatures(SAMPLE)
    assert [s.name for s in sigs] == ["add", "search"]


def test_private_functions_skipped_unless_requested():
    assert "_internal_helper" not in [s.name for s in parse_signatures(SAMPLE)]
    names = [s.name for s in parse_signatures(SAMPLE, include_private=True)]
    assert "_internal_helper" in names


def test_parameters_and_defaults():
    sig = parse_signatures(SAMPLE)[0]
    assert [p.name for p in sig.params] == ["a", "b"]
    assert [p.type_expr for p in sig.params] == ["Int", "Int"]
    assert sig.required == ["a"]
    assert sig.params[1].required is False
    assert sig.params[1].default == 1


def test_return_type_captured():
    assert parse_signatures(SAMPLE)[0].returns == "Int"
    assert parse_signatures(SAMPLE)[1].returns == "List<String>"


def test_doc_comment_becomes_description():
    sig = parse_signatures(SAMPLE)[1]
    assert "Search notes by phrase" in sig.description


def test_doc_comment_parameter_descriptions():
    sig = parse_signatures(SAMPLE)[1]
    by_name = {p.name: p for p in sig.params}
    assert by_name["query"].description == "words to look for"
    assert by_name["limit"].description == "maximum hits to return"


def test_default_doc_when_no_comment():
    sig = parse_signatures("fun bare(x: Int) -> Int:")[0]
    assert sig.doc == ""
    assert "bare" in sig.description


def test_rust_style_fn_is_supported():
    sig = parse_signatures("pub async fn fetch(url: String, retries: Int = 3) -> Map<String, Int> {")[0]
    assert sig.name == "fetch"
    assert sig.returns == "Map<String, Int>"
    assert sig.params[1].default == 3


def test_multiline_parameter_list():
    source = """\
fun build(
    title: String,
    count: Int = 2,
    tags: List<String> = [],
) -> Bool:
    return true
"""
    sig = parse_signatures(source)[0]
    assert [p.name for p in sig.params] == ["title", "count", "tags"]
    assert sig.required == ["title"]


def test_multiline_return_arrow():
    source = "fun widen(\n  value: Int\n)\n  -> Float:\n"
    sig = parse_signatures(source)[0]
    assert sig.returns == "Float"


def test_string_default_with_comma_is_one_param():
    sig = parse_signatures('fun greet(who: String = "a, b") -> String:')[0]
    assert len(sig.params) == 1
    assert sig.params[0].default == "a, b"


def test_bool_and_null_defaults():
    sig = parse_signatures("fun flag(on: Bool = true, extra: Any = nil):")[0]
    assert sig.params[0].default is True
    assert sig.params[1].default is None
    assert sig.required == []


def test_float_default():
    sig = parse_signatures("fun scale(factor: Float = 0.5):")[0]
    assert sig.params[0].default == 0.5
    assert isinstance(sig.params[0].default, float)


def test_unterminated_parameter_list_raises():
    with pytest.raises(SchemaError):
        parse_signatures("fun broken(a: Int,\n")


def test_non_string_source_rejected():
    with pytest.raises(TypeError):
        parse_signatures(b"fun x()")


def test_source_without_functions_returns_empty():
    assert parse_signatures("# just a comment\nlet x = 1\n") == []


# ------------------------------------------------------------------ type mapping
@pytest.mark.parametrize(
    "expr,expected",
    [
        ("Int", "integer"),
        ("i64", "integer"),
        ("Float", "number"),
        ("f64", "number"),
        ("Bool", "boolean"),
        ("String", "string"),
        ("Str", "string"),
        ("List<Int>", "array"),
        ("Vec<Bool>", "array"),
        ("Map<String, Int>", "object"),
        ("Tuple<Int, String>", "array"),
        ("Any", None),
        ("Unit", "null"),
    ],
)
def test_type_schema_primary_type(expr, expected):
    schema = type_schema(expr)
    assert schema.get("type") == expected


def test_type_schema_preserves_whisper_spelling():
    assert type_schema("Int")["x-whisper-type"] == "Int"


def test_nested_generics():
    schema = type_schema("List<Map<String, List<Int>>>")
    assert schema["type"] == "array"
    assert schema["items"]["type"] == "object"
    assert schema["items"]["additionalProperties"]["type"] == "array"
    assert schema["items"]["additionalProperties"]["items"]["type"] == "integer"


def test_optional_suffix_and_wrapper():
    suffix = type_schema("String?")
    wrapper = type_schema("Optional<Int>")
    assert suffix["anyOf"][1] == {"type": "null"}
    assert wrapper["anyOf"][0]["type"] == "integer"


def test_unknown_type_falls_back_to_string_with_annotation():
    schema = type_schema("NoteRecord")
    assert schema["type"] == "string"
    assert schema["x-whisper-type"] == "NoteRecord"


def test_empty_type_expression_is_permissive():
    assert type_schema("") == {}


# ------------------------------------------------------------------ emissions
def test_openai_tool_shape():
    sig = parse_signatures(SAMPLE)[0]
    tool = to_openai_tool(sig)
    assert tool["type"] == "function"
    function = tool["function"]
    assert function["name"] == "add"
    assert function["parameters"]["type"] == "object"
    assert function["parameters"]["required"] == ["a"]
    assert function["parameters"]["properties"]["a"]["type"] == "integer"
    json.dumps(tool)  # must be serialisable


def test_openai_tool_module_qualified_name():
    sig = parse_signatures(SAMPLE)[0]
    assert to_openai_tool(sig, description="custom")["function"]["name"] == "add"
    sig_ns = FunctionSignature(name="add", module="notes")
    assert to_openai_tool(sig_ns)["function"]["name"] == "notes.add"


def test_anthropic_tool_shape():
    sig = parse_signatures(SAMPLE)[0]
    tool = to_anthropic_tool(sig)
    assert set(tool) == {"name", "description", "input_schema"}
    assert tool["input_schema"]["properties"]["b"]["default"] == 1


def test_generate_tools_defaults_to_openai():
    tools = generate_tools(SAMPLE, module="notes")
    assert all(tool["type"] == "function" for tool in tools)
    assert tools[0]["function"]["name"] == "notes.add"


def test_generate_tools_anthropic_dialect():
    tools = generate_tools(SAMPLE, dialect="anthropic")
    assert "input_schema" in tools[0]
    assert "type" not in tools[0]


def test_generate_tools_rejects_unknown_dialect():
    with pytest.raises(ValueError):
        generate_tools(SAMPLE, dialect="gemini")


def test_generate_tools_is_deterministic():
    assert generate_tools(SAMPLE) == generate_tools(SAMPLE)


def test_response_schema_helper():
    sig = parse_signatures(SAMPLE)[0]
    assert sig.response_schema()["type"] == "integer"


def test_additional_properties_false_prevents_invented_args():
    sig = parse_signatures(SAMPLE)[0]
    assert sig.parameters_schema()["additionalProperties"] is False


# ------------------------------------------------------------------ real file
def test_tools_from_real_example_file():
    path = ROOT / "examples" / "fib_bench.wh"
    tools = tools_from_file(path)
    names = [tool["function"]["name"] for tool in tools]
    assert "fib_bench.sum_squares" in names
    square = next(t for t in tools if t["function"]["name"].endswith("sum_squares"))
    params = square["function"]["parameters"]
    assert params["properties"]["n"]["type"] == "integer"
    assert params["required"] == ["n"]


def test_tools_from_file_missing_path_raises():
    with pytest.raises(OSError):
        tools_from_file(ROOT / "examples" / "does_not_exist.wh")


# ------------------------------------------------------------------ callables
def _annotated(a: int, b: float = 1.5, tags: Optional[List[str]] = None,
               meta: Optional[Dict[str, str]] = None) -> bool:
    """Documented helper used as a tool."""
    return bool(a)


def test_from_callable_maps_annotations():
    sig = from_callable(_annotated)
    assert sig.name == "_annotated"
    assert sig.returns == "Bool"
    by_name = {p.name: p for p in sig.params}
    assert by_name["a"].type_expr == "Int"
    assert by_name["b"].default == 1.5
    assert by_name["tags"].type_expr == "List<String>?"
    assert by_name["meta"].type_expr == "Map<String, String>?"


def test_from_callable_uses_docstring():
    sig = from_callable(_annotated)
    assert "Documented helper" in sig.description


def test_from_callable_without_annotations_is_any():
    def plain(value):
        return value

    sig = from_callable(plain)
    assert sig.params[0].type_expr == "Any"
    assert sig.returns is None


def test_from_callable_rejects_variadics():
    def variadic(*args):
        return args

    with pytest.raises(SchemaError):
        from_callable(variadic)


def test_from_callable_requires_callable():
    with pytest.raises(TypeError):
        from_callable("not callable")  # type: ignore[arg-type]


def test_from_callable_openai_round_trip():
    tool = to_openai_tool(from_callable(_annotated, name="annotated"))
    assert tool["function"]["name"].endswith("annotated")
    assert tool["function"]["name"] == "test_whisp_362_tool_schema.annotated"
    assert tool["function"]["parameters"]["required"] == ["a"]


# ------------------------------------------------------------------ validation
def test_validate_accepts_good_arguments():
    sig = parse_signatures(SAMPLE)[0]
    assert validate_arguments(sig, {"a": 1, "b": 2}) == []


def test_validate_reports_missing_required():
    sig = parse_signatures(SAMPLE)[0]
    assert validate_arguments(sig, {}) == ["missing required argument 'a'"]


def test_validate_reports_unknown_argument():
    sig = parse_signatures(SAMPLE)[0]
    assert validate_arguments(sig, {"a": 1, "c": 3}) == ["unknown argument 'c'"]


def test_validate_reports_wrong_type():
    sig = parse_signatures(SAMPLE)[0]
    problems = validate_arguments(sig, {"a": "one"})
    assert problems and "expects integer" in problems[0]


def test_validate_bool_is_not_an_integer():
    sig = parse_signatures("fun takes(n: Int) -> Int:")[0]
    assert validate_arguments(sig, {"n": True})


def test_validate_array_and_object_types():
    sig = parse_signatures("fun f(items: List<Int>, opts: Map<String, Int>):")[0]
    assert validate_arguments(sig, {"items": [1, 2], "opts": {"a": 1}}) == []
    assert validate_arguments(sig, {"items": "nope", "opts": {}})


def test_validate_optional_accepts_null():
    sig = parse_signatures("fun f(note: String?):")[0]
    assert validate_arguments(sig, {"note": None}) == []


def test_validate_rejects_null_for_required():
    sig = parse_signatures(SAMPLE)[0]
    assert validate_arguments(sig, {"a": None})


def test_param_schema_includes_description_and_default():
    param = Param("limit", "Int", required=False, default=5, description="max hits")
    schema = param.schema()
    assert schema["default"] == 5
    assert schema["description"] == "max hits"


# ------------------------------------------------------------------ entry point
def test_module_runs_and_reports_pass_token():
    proc = subprocess.run(
        [sys.executable, "-m", "whisper_lang.ai.tool_schema"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert PASS_TOKEN in proc.stdout
    assert "validated arguments: []" in proc.stdout
    assert "expects integer" in proc.stdout
