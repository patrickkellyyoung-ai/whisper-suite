"""Tests for @tool decorator and auto-schema generation (WHISP2-012)."""

import enum
import sys
import unittest
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Tuple, Union

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.v2_ai import tool_decorator as td  # noqa: E402
from whisper_lang.v2_ai.tool_decorator import (  # noqa: E402
    TOOL_REGISTRY,
    ToolSchemaError,
    ToolSpec,
    annotation_to_schema,
    build_tool_schema,
    collect_tools,
    parse_docstring,
    tool,
)


class Priority(enum.IntEnum):
    LOW = 1
    HIGH = 5


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


@tool(register=False)
def create_task(title: str, priority: int, effort: float, expedited: bool = False) -> dict:
    """Create a maintenance task.

    Args:
        title: Short task title.
        priority: 1 (low) .. 5 (urgent).
        effort: Estimated hours.
        expedited: Skip the queue when true.

    Returns:
        The created task mapping.
    """
    return {"title": title, "priority": priority, "effort": effort,
            "expedited": expedited}


@tool(register=False)
def tag_me(tags: List[str], meta: Dict[str, int], pair: Tuple[int, str],
           unique: set[int], note: Optional[str] = None) -> dict:
    return {"tags": tags, "meta": meta, "pair": pair, "unique": unique, "note": note}


@tool(register=False)
def literals(mode: Literal["fast", "safe"], level: Priority,
             color: Color, count: Annotated[int, "how many"]) -> dict:
    return {"mode": mode, "level": level, "color": color, "count": count}


@tool(register=False)
def untested_any(value, anything: Any, union: Union[int, str]) -> dict:
    return {"value": value, "anything": anything, "union": union}


class ToolDecoratorTests(unittest.TestCase):
    def test_bare_decorator_callable_and_attributes(self):
        self.assertTrue(create_task.is_tool)
        self.assertEqual(create_task.tool_name, "create_task")
        self.assertIsInstance(create_task.tool_spec, ToolSpec)
        result = create_task("fix", 3, 1.5)
        self.assertEqual(result, {"title": "fix", "priority": 3, "effort": 1.5,
                                  "expedited": False})
        self.assertEqual(create_task.__name__, "create_task")
        self.assertIn("Create a maintenance task", create_task.__doc__)

    def test_schema_properties_required_defaults_and_docs(self):
        spec = create_task.tool_spec
        self.assertEqual(spec.name, "create_task")
        self.assertEqual(spec.description, "Create a maintenance task.")
        schema = spec.parameters
        self.assertEqual(schema["type"], "object")
        self.assertIs(schema["additionalProperties"], False)
        props = schema["properties"]
        self.assertEqual(props["title"], {"type": "string",
                                          "description": "Short task title."})
        self.assertEqual(props["priority"], {"type": "integer",
                                             "description": "1 (low) .. 5 (urgent)."})
        self.assertEqual(props["effort"], {"type": "number",
                                           "description": "Estimated hours."})
        self.assertEqual(props["expedited"], {
            "type": "boolean", "description": "Skip the queue when true.",
            "default": False})
        self.assertEqual(schema["required"], ["title", "priority", "effort"])

    def test_complex_type_schemas(self):
        props = tag_me.tool_schema["properties"]
        self.assertEqual(props["tags"], {"type": "array", "items": {"type": "string"}})
        self.assertEqual(props["meta"], {"type": "object",
                                         "additionalProperties": {"type": "integer"}})
        self.assertEqual(props["pair"], {
            "type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}],
            "minItems": 2, "maxItems": 2})
        self.assertEqual(props["unique"], {"type": "array", "items": {"type": "integer"},
                                           "uniqueItems": True})
        self.assertEqual(props["note"], {"anyOf": [{"type": "string"}, {"type": "null"}],
                                         "default": None})
        self.assertEqual(tag_me.tool_schema["required"],
                         ["tags", "meta", "pair", "unique"])

    def test_literals_enums_annotated_and_untyped(self):
        props = literals.tool_schema["properties"]
        self.assertEqual(props["mode"], {"enum": ["fast", "safe"], "type": "string"})
        self.assertEqual(props["level"], {"enum": [1, 5], "type": "integer"})
        self.assertEqual(props["color"], {"enum": ["red", "blue"], "type": "string"})
        self.assertEqual(props["count"], {"type": "integer", "description": "how many"})
        if props.get("title"):
            self.fail("unexpected property")

        loose = untested_any.tool_schema["properties"]
        self.assertEqual(loose["value"], {})
        self.assertEqual(loose["anything"], {})
        self.assertEqual(loose["union"], {"anyOf": [{"type": "integer"}, {"type": "string"}]})
        self.assertEqual(untested_any.tool_schema["required"],
                         ["value", "anything", "union"])

    def test_annotation_helpers_directly(self):
        self.assertEqual(annotation_to_schema(bool), {"type": "boolean"})
        self.assertEqual(annotation_to_schema(None), {"type": "null"})
        self.assertEqual(annotation_to_schema(int | None),
                         {"anyOf": [{"type": "integer"}, {"type": "null"}]})
        self.assertEqual(annotation_to_schema(list), {"type": "array"})
        self.assertEqual(annotation_to_schema(dict), {"type": "object"})
        self.assertEqual(annotation_to_schema(tuple), {"type": "array"})
        self.assertEqual(annotation_to_schema(Tuple[int, ...]),
                         {"type": "array", "items": {"type": "integer"}})
        self.assertEqual(annotation_to_schema(Literal["x"]),
                         {"enum": ["x"], "type": "string"})
        self.assertEqual(annotation_to_schema(Literal["x", 1]), {"enum": ["x", 1]})

    def test_docstring_parsing(self):
        summary, params = parse_docstring(
            "Do a thing with extras.\n\nMore detail.\n\nArgs:\n"
            "    alpha: first value\n"
            "    beta (int): second value that wraps\n        onto another line.\n\n"
            "Returns:\n    something\n")
        self.assertEqual(summary, "Do a thing with extras.")
        self.assertEqual(params["alpha"], "first value")
        self.assertEqual(params["beta"], "second value that wraps onto another line.")
        self.assertEqual(parse_docstring(None), ("", {}))
        self.assertEqual(parse_docstring(""),
                         ("", {}))
        summary2, params2 = parse_docstring("One line only")
        self.assertEqual(summary2, "One line only")
        self.assertEqual(params2, {})

    def test_description_override_and_strictness(self):
        registry = {}
        @tool(description="Custom text", strict=False, registry=registry)
        def alpha(x: int) -> int:
            """Original docstring summary."""
            return x
        spec = alpha.tool_spec
        self.assertEqual(spec.description, "Custom text")
        self.assertNotIn("additionalProperties", spec.parameters)
        self.assertIn("alpha", registry)
        self.assertEqual(registry["alpha"], spec)

    def test_registry_duplicate_and_overwrite(self):
        registry = {}
        @tool(registry=registry)
        def one(x: int) -> int:
            return x
        self.assertIn("one", registry)
        with self.assertRaises(ToolSchemaError):
            @tool(registry=registry)
            def one(x: int) -> int:  # pragma: no cover - redefinition
                return x
        @tool(registry=registry, overwrite=True)
        def one(x: str) -> str:
            return x
        self.assertEqual(registry["one"].parameters["properties"]["x"], {"type": "string"})
        @tool(register=False)
        def two(y: str) -> str:
            return y
        self.assertNotIn("two", registry)

        @tool(registry=registry, name="custom_name")
        def three(z: float) -> float:
            return z
        self.assertIn("custom_name", registry)
        self.assertEqual(three.tool_name, "custom_name")

    def test_name_and_callable_validation(self):
        with self.assertRaises(ToolSchemaError):
            @tool(register=False, name="bad name!")
            def f(x: int) -> int:
                return x
        with self.assertRaises(ToolSchemaError):
            tool("not callable")  # type: ignore[arg-type]
        with self.assertRaises(ToolSchemaError):
            build_tool_schema(123)  # type: ignore[arg-type]

    def test_variadic_and_positional_only_rejected(self):
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def variadic(*args: int) -> int:
                return len(args)
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def kwvariadic(**kwargs: int) -> int:
                return len(kwargs)
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def positional(x: int, /) -> int:
                return x

    def test_keyword_only_and_unjson_defaults(self):
        class Unserializable:
            pass
        marker = Unserializable()

        @tool(register=False)
        def kwonly(a: int, *, b: str = "x", c: Any = None, d: int = 0) -> dict:
            return {"a": a, "b": b, "c": c, "d": d}

        schema = kwonly.tool_schema
        props = schema["properties"]
        self.assertEqual(props["a"], {"type": "integer"})
        self.assertEqual(props["b"], {"type": "string", "default": "x"})
        self.assertEqual(props["c"], {"default": None})
        self.assertEqual(props["d"], {"type": "integer", "default": 0})
        self.assertEqual(schema["required"], ["a"])
        self.assertEqual(kwonly(1, b="y"), {"a": 1, "b": "y", "c": None, "d": 0})

        @tool(register=False)
        def bad_default(x: int = marker) -> int:
            return x
        self.assertNotIn("default", bad_default.tool_schema["properties"]["x"])
        self.assertEqual(bad_default.tool_schema["required"], [])

    def test_unsupported_annotations_and_bad_refs(self):
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def weird(x: complex) -> complex:
                return x
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def bad_dict(x: Dict[int, str]) -> dict:
                return {}
        with self.assertRaises(ToolSchemaError):
            @tool(register=False)
            def bad_ref(x: "NotDefinedAnywhere") -> int:  # noqa: F821
                return 1

    def test_adapters_and_copy_isolation(self):
        spec = create_task.tool_spec
        oa = create_task.to_openai_tool()
        self.assertEqual(oa["type"], "function")
        self.assertEqual(oa["function"]["name"], "create_task")
        self.assertEqual(oa["function"]["description"], "Create a maintenance task.")
        self.assertEqual(oa["function"]["parameters"], spec.parameters)
        oa["function"]["parameters"]["properties"]["title"]["type"] = "MUTATED"
        self.assertEqual(spec.parameters["properties"]["title"]["type"], "string")

        an = create_task.to_anthropic_tool()
        self.assertEqual(an["name"], "create_task")
        self.assertEqual(an["input_schema"], spec.parameters)
        self.assertNotIn("type", an)

        mcp = create_task.to_mcp_tool()
        self.assertEqual(mcp["inputSchema"], spec.parameters)
        self.assertEqual(spec.as_dict(), {
            "name": "create_task",
            "description": "Create a maintenance task.",
            "parameters": spec.parameters,
        })

    def test_build_schema_direct_and_collect_tools(self):
        def plain(a: int, b: str = "hi") -> str:
            """Plain helper.

            Args:
                a: first.
            """
            return b * a
        schema = build_tool_schema(plain)
        self.assertEqual(schema["name"], "plain")
        self.assertEqual(schema["description"], "Plain helper.")
        self.assertEqual(schema["parameters"]["required"], ["a"])
        self.assertEqual(schema["parameters"]["properties"]["a"],
                         {"type": "integer", "description": "first."})
        self.assertNotIn("plain", TOOL_REGISTRY)

        def not_a_tool(x: int) -> int:
            return x

        namespace = {"create_task": create_task, "plain": plain, "noise": not_a_tool,
                     "alias": create_task}
        specs = collect_tools(namespace)
        self.assertEqual([s.name for s in specs], ["create_task"])
        self.assertEqual(len(specs), 1)
        self.assertEqual(specs[0].name, "create_task")

        namespace2 = {"a": create_task, "b": literals, "c": tag_me,
                      "d": untested_any, "e": plain}
        names = [s.name for s in collect_tools(namespace2)]
        self.assertEqual(names, ["create_task", "literals", "tag_me", "untested_any"])

    def test_unittest_present_and_module_token(self):
        self.assertEqual(td.PASS_TOKEN, "WHISP2_012_OK")


if __name__ == "__main__":
    unittest.main()
