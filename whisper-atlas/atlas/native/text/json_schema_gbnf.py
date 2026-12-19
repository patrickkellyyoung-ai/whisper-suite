"""JSON Schema -> GBNF grammar compiler for `response_format: json_schema` (ATLAS3-092).

GBNF is the grammar format the native sampler uses to constrain output. The
compiler handles this JSON Schema subset and raises ``SchemaError`` for any
other keyword, so an unsupported schema never silently produces a weaker
grammar:

* ``type``: object, array, string, number, integer, boolean, null
* ``properties`` with ``required``: required keys are emitted in declared
  order; optional keys may be omitted, with commas placed correctly
* ``items`` for arrays, with ``minItems`` (0 or 1)
* ``enum`` and ``const`` (string, number, boolean, null values)
* ``anyOf`` and ``oneOf`` as alternation
* ``title``, ``description``, ``$schema``, ``default``, ``examples`` are ignored

Whitespace is allowed between JSON tokens. ``compile_schema`` returns the
grammar text, with ``root`` as the start rule.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

IGNORED = {"title", "description", "$schema", "default", "examples", "$id"}
SUPPORTED = {"type", "properties", "required", "items", "minItems", "enum", "const",
             "anyOf", "oneOf"} | IGNORED


class SchemaError(ValueError):
    """Raised for schemas outside the supported subset."""


PRIMITIVES = r'''ws ::= [ \t\n]*
string ::= "\"" ( [^"\\] | "\\" ["\\/bfnrt] )* "\""
integer ::= "-"? ( "0" | [1-9] [0-9]* )
number ::= integer ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
boolean ::= "true" | "false"
null ::= "null"
'''


def _gbnf_literal(text: str) -> str:
    esc = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{esc}"'


def _json_literal(value: Any) -> str:
    if value is None or isinstance(value, (bool, int, float, str)):
        return _gbnf_literal(json.dumps(value))
    raise SchemaError("enum/const values must be scalars")


class _Compiler:
    def __init__(self) -> None:
        self.rules: list[tuple[str, str]] = []
        self.counter = 0

    def fresh(self, base: str) -> str:
        self.counter += 1
        return f"{base}-{self.counter}"

    def add(self, name: str, body: str) -> str:
        self.rules.append((name, body))
        return name

    def value(self, schema: Mapping[str, Any], name_hint: str) -> str:
        for key in schema:
            if key not in SUPPORTED:
                raise SchemaError(f"unsupported keyword {key!r}")
        if "const" in schema:
            return self.add(self.fresh(name_hint), _json_literal(schema["const"]))
        if "enum" in schema:
            vals = schema["enum"]
            if not isinstance(vals, list) or not vals:
                raise SchemaError("enum must be a non-empty list")
            body = " | ".join(_json_literal(v) for v in vals)
            return self.add(self.fresh(name_hint), body)
        for combo in ("anyOf", "oneOf"):
            if combo in schema:
                opts = schema[combo]
                if not isinstance(opts, list) or not opts:
                    raise SchemaError(f"{combo} must be a non-empty list")
                names = [self.value(s, f"{name_hint}-alt") for s in opts]
                return self.add(self.fresh(name_hint), " | ".join(names))
        t = schema.get("type")
        if t == "string":
            return "string"
        if t == "integer":
            return "integer"
        if t == "number":
            return "number"
        if t == "boolean":
            return "boolean"
        if t == "null":
            return "null"
        if t == "array":
            return self.array(schema, name_hint)
        if t == "object":
            return self.obj(schema, name_hint)
        raise SchemaError(f"unsupported or missing type {t!r}")

    def array(self, schema: Mapping[str, Any], hint: str) -> str:
        items = schema.get("items")
        if not isinstance(items, Mapping):
            raise SchemaError("array schemas need an 'items' object")
        min_items = schema.get("minItems", 0)
        if min_items not in (0, 1):
            raise SchemaError("minItems must be 0 or 1")
        item = self.value(items, f"{hint}-item")
        tail = self.add(self.fresh(f"{hint}-tail"), f'("," ws {item} ws)*')
        if min_items == 1:
            body = f'"[" ws {item} ws {tail} "]"'
        else:
            body = f'"[" ws ( {item} ws {tail} )? "]"'
        return self.add(self.fresh(hint), body)

    def obj(self, schema: Mapping[str, Any], hint: str) -> str:
        props = schema.get("properties", {})
        if not isinstance(props, Mapping):
            raise SchemaError("properties must be an object")
        required = set(schema.get("required", []))
        unknown = required - set(props)
        if unknown:
            raise SchemaError(f"required names missing from properties: {sorted(unknown)}")
        keys = list(props)
        n = len(keys)
        if n == 0:
            return self.add(self.fresh(hint), '"{" ws "}"')
        kvs = []
        for k in keys:
            vname = self.value(props[k], f"{hint}-{len(kvs)}")
            kvs.append(f"{_gbnf_literal(json.dumps(k))} ws \":\" ws {vname}")
        # U_i: items from i, each with a leading comma (may be empty).
        # T_i: items from i, without a leading comma (may be empty).
        u_names: list[str] = [""] * (n + 1)
        t_names: list[str] = [""] * (n + 1)
        u_names[n] = self.add(self.fresh(f"{hint}-u"), '""')
        t_names[n] = self.add(self.fresh(f"{hint}-t"), '""')
        for i in range(n - 1, -1, -1):
            optional = keys[i] not in required
            item = kvs[i]
            if optional:
                u_body = f'( ws "," ws {item} {u_names[i + 1]} ) | {u_names[i + 1]}'
                t_body = f'( {item} {u_names[i + 1]} ) | {t_names[i + 1]}'
            else:
                u_body = f'ws "," ws {item} {u_names[i + 1]}'
                t_body = f"{item} {u_names[i + 1]}"
            u_names[i] = self.add(self.fresh(f"{hint}-u"), u_body)
            t_names[i] = self.add(self.fresh(f"{hint}-t"), t_body)
        return self.add(self.fresh(hint), f'"{{" ws {t_names[0]} ws "}}"')


def compile_schema(schema: Mapping[str, Any]) -> str:
    """Return GBNF grammar text whose start rule is ``root``."""
    if not isinstance(schema, Mapping):
        raise SchemaError("schema must be an object")
    c = _Compiler()
    top = c.value(schema, "root")
    # Surrounding whitespace is allowed, as json.loads allows it.
    lines = [f"root ::= ws {top} ws"]
    seen: set[str] = set()
    for name, body in c.rules:
        if name in seen:
            raise SchemaError(f"internal: duplicate rule {name}")
        seen.add(name)
        lines.append(f"{name} ::= {body}")
    return "\n".join(lines) + "\n" + PRIMITIVES
