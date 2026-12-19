"""Function-call JSON schemas from Whisper ``fun`` signatures (WHISP-362).

To let a model call Whisper code we must describe each function to it in the
dialect every provider understands: a JSON Schema ``object`` of named
parameters plus a ``required`` list.  Hand-writing those descriptions drifts
from the source the moment a parameter changes, so this module derives them
from the declarations themselves.

Supported declarations
----------------------
Both spellings found in the tree are accepted::

    fun add(a: Int, b: Int) -> Int:
    fn fetch(url: String, retries: Int = 3) -> Map<String, Any> {

Parameters may span several lines, carry defaults, and be documented by the
comment block directly above the declaration.

Type mapping
------------
===================  ===============================
Whisper type         JSON Schema
===================  ===============================
``Int``, ``i64``     ``{"type": "integer"}``
``Float``, ``f64``   ``{"type": "number"}``
``Bool``             ``{"type": "boolean"}``
``String``, ``Str``  ``{"type": "string"}``
``List<T>``          ``{"type": "array", "items": ...}``
``Map<K, V>``        ``{"type": "object", ...}``
``T?``/``Optional<T>`` ``anyOf`` with ``null``
``Any``              ``{}`` (accepts anything)
===================  ===============================

Unrecognised types fall back to ``{"type": "string"}`` with the original
spelling preserved in an ``x-whisper-type`` annotation, so a struct parameter
is never silently mis-described as a primitive.

Python callables are supported too (:func:`from_callable`), which lets tools
implemented in the stdlib appear in the same registry as ``.wh`` functions.

Example
-------
>>> sig = parse_signatures("fun add(a: Int, b: Int = 1) -> Int:")[0]
>>> tool = to_openai_tool(sig)
>>> tool["function"]["parameters"]["required"]
['a']
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "PASS_TOKEN",
    "SchemaError",
    "Param",
    "FunctionSignature",
    "parse_signatures",
    "generate_tools",
    "tools_from_file",
    "to_openai_tool",
    "to_anthropic_tool",
    "from_callable",
    "validate_arguments",
]

PASS_TOKEN = "WHISP-362 PASS"

_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DECL_RE = re.compile(
    r"^\s*(?:pub\s+)?(?:async\s+)?(?:fun|fn)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
)
_COMMENT_RE = re.compile(r"^\s*(?:#|//)+\s?(.*)$")

_INT_TYPES = {"int", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize"}
_FLOAT_TYPES = {"float", "f32", "f64", "double"}
_BOOL_TYPES = {"bool", "boolean"}
_STR_TYPES = {"string", "str", "text", "char"}
_NULL_TYPES = {"unit", "void", "nil", "none", "null"}
_ANY_TYPES = {"any", "anytype", "unknown", "json"}


class SchemaError(ValueError):
    """Raised when a declaration cannot be turned into a usable schema."""


@dataclass(frozen=True)
class Param:
    """One declared parameter."""

    name: str
    type_expr: str
    required: bool = True
    default: Any = None
    description: str = ""

    def schema(self) -> Dict[str, Any]:
        data = type_schema(self.type_expr)
        if self.description:
            data = {**data, "description": self.description}
        if not self.required:
            data = {**data, "default": self.default}
        return data


@dataclass(frozen=True)
class FunctionSignature:
    """A parsed Whisper function declaration."""

    name: str
    params: Tuple[Param, ...] = ()
    returns: Optional[str] = None
    doc: str = ""
    module: str = ""
    source: str = field(default="", compare=False)

    @property
    def required(self) -> List[str]:
        return [p.name for p in self.params if p.required]

    def tool_name(self) -> str:
        return f"{self.module}.{self.name}" if self.module else self.name

    @property
    def description(self) -> str:
        if self.doc:
            return self.doc
        return f"Calls the Whisper function {self.name}."

    def parameters_schema(self) -> Dict[str, Any]:
        properties = {p.name: p.schema() for p in self.params}
        schema: Dict[str, Any] = {"type": "object", "properties": properties}
        if self.required:
            schema["required"] = self.required
        schema["additionalProperties"] = False
        return schema

    def response_schema(self) -> Dict[str, Any]:
        return type_schema(self.returns or "Any")


# ------------------------------------------------------------------ types
def _split_generic(expr: str) -> Tuple[str, Optional[str]]:
    match = re.match(r"^([A-Za-z_][\w.]*)\s*<(.*)>$", expr.strip())
    if not match:
        return expr.strip(), None
    return match.group(1), match.group(2)


def _split_top_level(text: str, separator: str = ",") -> List[str]:
    parts, depth, quote, current = [], 0, "", []
    for char in text:
        if quote:
            current.append(char)
            if char == quote:
                quote = ""
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth -= 1
        if char == separator and depth == 0:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    tail = "".join(current)
    if tail.strip():
        parts.append(tail)
    return [part.strip() for part in parts if part.strip()]


def type_schema(type_expr: str) -> Dict[str, Any]:
    """Translate a Whisper type expression into JSON Schema."""
    expr = (type_expr or "").strip()
    if not expr:
        return {}
    optional = False
    if expr.endswith("?"):
        optional = True
        expr = expr[:-1].strip()
    base, inner = _split_generic(expr)
    lowered = base.lower()
    if lowered == "optional" and inner is not None:
        optional = True
        expr = inner.strip()
        base, inner = _split_generic(expr)
        lowered = base.lower()

    annotation = {"x-whisper-type": type_expr.strip()}
    if lowered in _INT_TYPES:
        schema: Dict[str, Any] = {"type": "integer"}
    elif lowered in _FLOAT_TYPES:
        schema = {"type": "number"}
    elif lowered in _BOOL_TYPES:
        schema = {"type": "boolean"}
    elif lowered in _STR_TYPES:
        schema = {"type": "string"}
    elif lowered in _NULL_TYPES:
        schema = {"type": "null"}
    elif lowered in _ANY_TYPES:
        schema = {}
    elif lowered in ("list", "vec", "array", "sequence") and inner is not None:
        schema = {"type": "array", "items": type_schema(inner)}
    elif lowered in ("map", "dict", "dictionary", "record") and inner is not None:
        pieces = _split_top_level(inner)
        value_type = pieces[1] if len(pieces) > 1 else "Any"
        schema = {"type": "object", "additionalProperties": type_schema(value_type)}
    elif lowered in ("tuple", "pair") and inner is not None:
        items = [type_schema(piece) for piece in _split_top_level(inner)]
        schema = {"type": "array", "prefixItems": items, "items": {}}
    else:
        schema = {"type": "string"}

    if optional:
        return {"anyOf": [schema, {"type": "null"}], **annotation}
    if schema:
        return {**schema, **annotation}
    return dict(annotation)


# ------------------------------------------------------------------ parsing
def _literal(text: str) -> Any:
    raw = text.strip()
    lowered = raw.lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    if lowered in ("nil", "none", "null"):
        return None
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        return raw[1:-1]
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def _parse_param(text: str, doc_map: Mapping[str, str]) -> Param:
    piece = text.strip()
    if not piece:
        raise SchemaError("empty parameter")
    default_marker = None
    depth = 0
    for index, char in enumerate(piece):
        if char in "<([{":
            depth += 1
        elif char in ">)]}":
            depth -= 1
        elif char == "=" and depth == 0:
            default_marker = index
            break
    if default_marker is None:
        head, default_text = piece, None
    else:
        head, default_text = piece[:default_marker], piece[default_marker + 1:]
    if ":" in head:
        name, type_expr = head.split(":", 1)
    else:
        name, type_expr = head, "Any"
    name = name.strip()
    if not _NAME_RE.match(name):
        raise SchemaError(f"invalid parameter name: {name!r}")
    return Param(
        name=name,
        type_expr=type_expr.strip() or "Any",
        required=default_text is None,
        default=_literal(default_text) if default_text is not None else None,
        description=doc_map.get(name, ""),
    )


def _doc_map(doc: str) -> Dict[str, str]:
    """Pull ``name: text`` or ``name - text`` lines out of a doc block."""
    found: Dict[str, str] = {}
    for line in doc.splitlines():
        match = re.match(r"^\s*([A-Za-z_]\w*)\s*(?::|--?)\s*(.+)$", line)
        if match:
            found[match.group(1)] = match.group(2).strip()
    return found


def _collect_doc(lines: Sequence[str], index: int) -> str:
    collected: List[str] = []
    cursor = index - 1
    while cursor >= 0:
        match = _COMMENT_RE.match(lines[cursor])
        if not match:
            break
        collected.append(match.group(1).rstrip())
        cursor -= 1
    collected.reverse()
    return "\n".join(line for line in collected if line).strip()


def parse_signatures(
    source: str,
    *,
    module: str = "",
    include_private: bool = False,
) -> List[FunctionSignature]:
    """Parse every ``fun``/``fn`` declaration in ``source``."""
    if not isinstance(source, str):
        raise TypeError("source must be str")
    lines = source.splitlines()
    signatures: List[FunctionSignature] = []
    for index, line in enumerate(lines):
        match = _DECL_RE.match(line)
        if not match:
            continue
        name = match.group(1)
        if name.startswith("_") and not include_private:
            continue
        text, end_index = _scan_declaration(lines, index, match)
        params: List[Param] = []
        doc_map: Dict[str, str] = {}
        doc = _collect_doc(lines, index)
        if doc:
            doc_map = _doc_map(doc)
        if text.strip():
            for piece in _split_top_level(text):
                params.append(_parse_param(piece, doc_map))
        if not _NAME_RE.match(name):
            raise SchemaError(f"invalid function name: {name!r}")
        return_type = _return_type(lines, index, end_index)
        signatures.append(
            FunctionSignature(
                name=name,
                params=tuple(params),
                returns=return_type,
                doc=doc,
                module=module,
                source=line.strip(),
            )
        )
    return signatures


def _scan_declaration(lines: Sequence[str], start: int, match: re.Match) -> Tuple[str, int]:
    """Return the parameter text and the line index where the list closes."""
    depth = 1
    pieces: List[str] = []
    remainder = lines[start][match.end():]
    line_index = start
    position = 0
    while True:
        while position < len(remainder):
            char = remainder[position]
            if char in "(<[":
                depth += 1
            elif char in ")>]":
                depth -= 1
                if depth == 0:
                    pieces.append(remainder[:position])
                    return "".join(pieces), line_index
            position += 1
        pieces.append(remainder + "\n")
        line_index += 1
        if line_index >= len(lines):
            raise SchemaError(f"unterminated parameter list for {match.group(1)}")
        remainder = lines[line_index]
        position = 0


def _return_type(lines: Sequence[str], start: int, end_index: int) -> Optional[str]:
    tail = lines[end_index]
    close = tail.find(")")
    after = tail[close + 1:] if close >= 0 else ""
    if not after.strip() and end_index + 1 < len(lines):
        after = lines[end_index + 1]
    match = re.search(r"->\s*([^:{]+)", after)
    if not match:
        return None
    return match.group(1).strip()


# ------------------------------------------------------------------ emission
def to_openai_tool(sig: FunctionSignature, *, description: Optional[str] = None) -> Dict[str, Any]:
    """OpenAI / OpenAI-compatible ``tools[]`` entry."""
    return {
        "type": "function",
        "function": {
            "name": sig.tool_name(),
            "description": description or sig.description,
            "parameters": sig.parameters_schema(),
        },
    }


def to_anthropic_tool(sig: FunctionSignature, *, description: Optional[str] = None) -> Dict[str, Any]:
    """Anthropic ``tools[]`` entry (no nested ``function`` object)."""
    return {
        "name": sig.tool_name(),
        "description": description or sig.description,
        "input_schema": sig.parameters_schema(),
    }


def generate_tools(
    source: str,
    *,
    module: str = "",
    dialect: str = "openai",
    include_private: bool = False,
) -> List[Dict[str, Any]]:
    """Return provider-ready tool definitions for every declaration."""
    if dialect not in ("openai", "anthropic"):
        raise ValueError("dialect must be 'openai' or 'anthropic'")
    emitter = to_openai_tool if dialect == "openai" else to_anthropic_tool
    return [
        emitter(sig)
        for sig in parse_signatures(source, module=module, include_private=include_private)
    ]


def tools_from_file(
    path: Path | str,
    *,
    module: Optional[str] = None,
    dialect: str = "openai",
    include_private: bool = False,
) -> List[Dict[str, Any]]:
    """Parse a ``.wh`` file and return its tool definitions."""
    target = Path(path)
    source = target.read_text(encoding="utf-8")
    return generate_tools(
        source,
        module=module if module is not None else target.stem,
        dialect=dialect,
        include_private=include_private,
    )


# ------------------------------------------------------------------ callables
_PY_TYPES: Dict[Any, str] = {
    int: "Int",
    float: "Float",
    bool: "Bool",
    str: "String",
    type(None): "Unit",
}

_TYPING_MAP = {
    "List": "List",
    "Sequence": "List",
    "Iterable": "List",
    "Tuple": "Tuple",
    "Dict": "Map",
    "Mapping": "Map",
    "Optional": "Optional",
}


_PY_NAME_MAP = {"int": "Int", "float": "Float", "bool": "Bool",
                "str": "String", "none": "Unit", "nonetype": "Unit"}


def _annotation_to_expr(annotation: Any) -> str:
    if annotation is inspect.Parameter.empty or annotation is None:
        return "Any"
    if isinstance(annotation, str):
        # Stringified by ``from __future__ import annotations`` and not
        # resolvable here; normalise the builtin names we can map safely.
        return _PY_NAME_MAP.get(annotation.strip().lower(), annotation.strip())
    if annotation in _PY_TYPES:
        return _PY_TYPES[annotation]
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is None:
        return getattr(annotation, "__name__", str(annotation))
    if origin is typing.Union or str(origin) == "<class 'types.UnionType'>":
        remainder = [arg for arg in args if arg is not type(None)]
        if len(remainder) == 1:
            return _annotation_to_expr(remainder[0]) + "?"
        return "|".join(_annotation_to_expr(arg) for arg in remainder)
    origin_name = getattr(origin, "__name__", "Any")
    # ``typing.List`` reports origin ``list`` on 3.9+, so normalise both.
    name = _TYPING_MAP.get(origin_name) or _TYPING_MAP.get(origin_name.capitalize(), origin_name)
    if name == "Optional" and args:
        return _annotation_to_expr(args[0]) + "?"
    return f"{name}<{', '.join(_annotation_to_expr(arg) for arg in args)}>"


def from_callable(fn: Callable[..., Any], *, name: Optional[str] = None,
                  description: Optional[str] = None) -> FunctionSignature:
    """Build a signature from a Python callable and its type hints."""
    if not callable(fn):
        raise TypeError("fn must be callable")
    signature = inspect.signature(fn)
    try:
        hints = typing.get_type_hints(fn)
    except Exception:  # unresolvable forward refs: fall back to raw annotations
        hints = {}
    params: List[Param] = []
    for param in signature.parameters.values():
        annotation = hints.get(param.name, param.annotation)
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise SchemaError("variadic parameters cannot be described as tools")
        required = param.default is inspect.Parameter.empty
        params.append(
            Param(
                name=param.name,
                type_expr=_annotation_to_expr(annotation),
                required=required,
                default=None if required else param.default,
            )
        )
    returns = _annotation_to_expr(hints.get("return", signature.return_annotation))
    doc = description if description is not None else (inspect.getdoc(fn) or "")
    return FunctionSignature(
        name=name or getattr(fn, "__name__", "tool"),
        params=tuple(params),
        returns=returns if returns != "Any" else None,
        doc=doc,
        module=getattr(fn, "__module__", "") or "",
    )


# ------------------------------------------------------------------ validation
def validate_arguments(
    sig: FunctionSignature,
    arguments: Mapping[str, Any],
) -> List[str]:
    """Return human-readable problems with ``arguments`` (empty means valid)."""
    problems: List[str] = []
    known = {p.name: p for p in sig.params}
    for name in arguments:
        if name not in known:
            problems.append(f"unknown argument {name!r}")
    for param in sig.params:
        if param.name not in arguments:
            if param.required:
                problems.append(f"missing required argument {param.name!r}")
            continue
        problem = _check_value(param, arguments[param.name])
        if problem:
            problems.append(problem)
    return problems


def _base_schema(expr: str) -> Dict[str, Any]:
    schema = type_schema(expr)
    if "anyOf" in schema:
        options = [option for option in schema["anyOf"] if option.get("type") != "null"]
        return options[0] if options else {}
    return schema


def _check_value(param: Param, value: Any) -> Optional[str]:
    schema = _base_schema(param.type_expr)
    expected = schema.get("type")
    optional = type_schema(param.type_expr).get("anyOf") is not None
    if value is None:
        return None if optional else f"argument {param.name!r} does not accept null"
    checks = {
        "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
        "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
        "boolean": lambda v: isinstance(v, bool),
        "string": lambda v: isinstance(v, str),
        "array": lambda v: isinstance(v, (list, tuple)),
        "object": lambda v: isinstance(v, dict),
    }
    check = checks.get(expected)
    if check and not check(value):
        return f"argument {param.name!r} expects {expected}, got {type(value).__name__}"
    return None


def main(argv: Optional[List[str]] = None) -> int:
    """Demo: generate OpenAI tool schemas from a Whisper source snippet."""
    source = (
        "# Add two integers and return the sum\n"
        "fun add(a: Int, b: Int = 1) -> Int:\n"
        "    return a + b\n"
        "\n"
        "# Search notes by phrase\n"
        "# query: words to look for\n"
        "# limit: maximum hits to return\n"
        "fun search(query: String, limit: Int = 10, tags: List<String> = []) -> List<String>:\n"
        "    return []\n"
    )
    tools = generate_tools(source, module="notes")
    print(json.dumps(tools, indent=2, sort_keys=True))
    assert [tool["function"]["name"] for tool in tools] == ["notes.add", "notes.search"]
    add = tools[0]["function"]["parameters"]
    assert add["required"] == ["a"]
    assert add["properties"]["b"]["default"] == 1
    search = tools[1]["function"]["parameters"]["properties"]
    assert search["tags"]["type"] == "array"
    assert search["query"]["description"] == "words to look for"
    print("validated arguments:", validate_arguments(
        parse_signatures(source, module="notes")[1], {"query": "swarm", "limit": 3}))
    print("rejected arguments:", validate_arguments(
        parse_signatures(source, module="notes")[0], {"a": "not a number"}))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
