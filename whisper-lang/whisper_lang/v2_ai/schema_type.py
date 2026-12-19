"""Compile Whisper schema declarations to strict JSON Schema 2020-12 objects."""
from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import quote

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.lexer import Span
from whisper_lang.frontend.unified_parser import SchemaDecl, parse_module

_PRIMITIVES = {
    "str": "string", "string": "string", "bool": "boolean",
    "int": "integer", "i32": "integer", "i64": "integer",
    "float": "number", "f32": "number", "f64": "number", "none": "null",
}


class SchemaTypeError(ValueError):
    def __init__(self, message: str, span: Span | None = None) -> None:
        self.span = span
        location = f" (line {span.line}, col {span.col})" if span else ""
        super().__init__(f"{message}{location}")


def compile_schema(source: str, root: str) -> dict[str, object]:
    """Compile the selected root and its reachable schema definitions.

    Every field is required and objects reject extra keys. A ``T?`` field
    accepts JSON null, but remains required by the structured output schema.
    """
    declarations: dict[str, SchemaDecl] = {}
    for item in parse_module(source).items:
        if not isinstance(item, SchemaDecl):
            continue
        if item.name in declarations or item.name in _PRIMITIVES or item.name == "list":
            raise SchemaTypeError(f"Duplicate or reserved schema name {item.name!r}", item.span)
        declarations[item.name] = item
    if root not in declarations:
        raise SchemaTypeError(f"Schema {root!r} is not declared")

    definitions: dict[str, dict[str, object]] = {}
    pending: dict[str, None] = {}

    def field_type(annotation: str, span: Span) -> dict[str, object]:
        if annotation.endswith("?"):
            return {"anyOf": [field_type(annotation[:-1], span), {"type": "null"}]}
        if annotation.startswith("list[") and annotation.endswith("]"):
            return {"type": "array", "items": field_type(annotation[5:-1], span)}
        if annotation in _PRIMITIVES:
            return {"type": _PRIMITIVES[annotation]}
        if annotation in declarations:
            if annotation not in definitions:
                pending.setdefault(annotation, None)
            return {"$ref": f"#/$defs/{quote(annotation, safe='')}"}
        raise SchemaTypeError(f"Unsupported schema field type {annotation!r}", span)

    def object_type(decl: SchemaDecl) -> dict[str, object]:
        properties: dict[str, object] = {}
        for field in decl.fields:
            if field.name in properties:
                raise SchemaTypeError(f"Duplicate schema field {field.name!r}", field.span)
            if field.type is None:
                raise SchemaTypeError(f"Schema field {field.name!r} requires a type", field.span)
            properties[field.name] = field_type(field.type, field.span)
        return {
            "type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False,
        }

    result: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": root,
        **object_type(declarations[root]),
    }
    while pending:
        name = next(iter(pending))
        del pending[name]
        if name not in definitions:
            definitions[name] = object_type(declarations[name])
    if definitions:
        result["$defs"] = definitions
    return result


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_010_schema_type.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-010-R2 OUTPUT SCHEMA PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
