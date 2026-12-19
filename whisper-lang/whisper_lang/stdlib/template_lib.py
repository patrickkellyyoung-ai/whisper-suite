"""Small data-only templates: escaped variables, if/else and bounded for loops.

There is no eval, attribute access, callable invocation, raw-HTML filter or include.
Disable autoescape explicitly for trusted code/plain-text generation only.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)

import html
import math
import re
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class TemplateError(ValueError):
    pass


_PATH = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*")
_TOKENS = re.compile(r"({{.*?}}|{%.*?%})", re.DOTALL)
_FOR = re.compile(r"for ([A-Za-z][A-Za-z0-9_]*) in (.+)")


def _path(expression: str) -> str:
    if not _PATH.fullmatch(expression):
        raise TemplateError(f"Only dotted data names are supported: {expression!r}")
    return expression


def _parse(parts: list[str], position: int = 0, stops: tuple[str, ...] = (), depth: int = 0):
    if depth > 64:
        raise TemplateError("Template nesting exceeds 64 levels")
    nodes = []
    while position < len(parts):
        part = parts[position]
        position += 1
        if part.startswith("{{"):
            if not part.endswith("}}"):
                raise TemplateError("Unbalanced template delimiters")
            nodes.append(("value", _path(part[2:-2].strip())))
        elif part.startswith("{%"):
            if not part.endswith("%}"):
                raise TemplateError("Unbalanced template delimiters")
            command = part[2:-2].strip()
            if command in stops:
                return nodes, position, command
            if command.startswith("if "):
                expression = command[3:].strip()
                negate = expression.startswith("not ")
                expression = _path(expression[4:].strip() if negate else expression)
                yes, position, closing = _parse(parts, position, ("else", "endif"), depth + 1)
                no = []
                if closing == "else":
                    no, position, _ = _parse(parts, position, ("endif",), depth + 1)
                nodes.append(("if", expression, negate, yes, no))
            elif (match := _FOR.fullmatch(command)):
                variable, expression = match.groups()
                if variable == "loop":
                    raise TemplateError("'loop' is reserved for loop metadata")
                expression = _path(expression.strip())
                body, position, _ = _parse(parts, position, ("endfor",), depth + 1)
                nodes.append(("for", variable, expression, body))
            else:
                raise TemplateError(f"Unexpected template directive: {command!r}")
        else:
            if any(delimiter in part for delimiter in ("{{", "{%", "}}", "%}")):
                raise TemplateError("Unbalanced template delimiters")
            nodes.append(("text", part))
    if stops:
        raise TemplateError("Unclosed template block; expected " + " or ".join(stops))
    return nodes, position, None


def _data(value, budget: list[int], depth: int = 0):
    budget[0] -= 1
    if budget[0] < 0 or depth > 64:
        raise TemplateError("Context data exceeds the size or nesting limit")
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise TemplateError("Context numbers must be finite")
        return value
    if type(value) in (tuple, list):
        return [_data(item, budget, depth + 1) for item in value]
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TemplateError("Context dictionaries require string keys")
        return {key: _data(item, budget, depth + 1) for key, item in value.items()}
    raise TemplateError(f"Context supports only data, not {type(value).__name__} objects")


def _lookup(scope: dict, expression: str):
    value = scope
    for component in expression.split("."):
        if type(value) is not dict or component not in value:
            raise TemplateError(f"Missing template variable: {expression}")
        value = value[component]
    return value


class Template:
    def __init__(self, source: str):
        if not isinstance(source, str):
            raise TemplateError("Template source must be a string")
        if len(source) > 1024 * 1024:
            raise TemplateError("Template source exceeds 1048576 characters")
        self._nodes = _parse(_TOKENS.split(source))[0]

    def render(self, context: dict, *, autoescape: bool = True,
               max_output: int = 1024 * 1024, max_iterations: int = 10000) -> str:
        if type(context) is not dict:
            raise TemplateError("Template context must be a data dictionary")
        if type(autoescape) is not bool:
            raise TemplateError("autoescape must be boolean")
        for name, value in (("max_output", max_output), ("max_iterations", max_iterations)):
            if type(value) is not int or value < 0:
                raise TemplateError(f"{name} must be a nonnegative integer")
        scope = _data(context, [100000])
        output = []
        size = 0
        iterations = 0

        def append(text):
            nonlocal size
            size += len(text)
            if size > max_output:
                raise TemplateError("Rendered output exceeds max_output characters")
            output.append(text)

        def visit(nodes, bindings):
            nonlocal iterations
            for node in nodes:
                kind = node[0]
                if kind == "text":
                    append(node[1])
                elif kind == "value":
                    value = _lookup(bindings, node[1])
                    if type(value) in (list, dict):
                        raise TemplateError("Render scalar values, not whole containers")
                    text = "" if value is None else str(value)
                    append(html.escape(text, quote=True) if autoescape else text)
                elif kind == "if":
                    selected = bool(_lookup(bindings, node[1])) != node[2]
                    visit(node[3] if selected else node[4], bindings)
                else:
                    values = _lookup(bindings, node[2])
                    if type(values) is not list:
                        raise TemplateError("For loops require a list or tuple of data")
                    for index, value in enumerate(values):
                        iterations += 1
                        if iterations > max_iterations:
                            raise TemplateError("Template loops exceed max_iterations")
                        local = {**bindings, node[1]: value,
                                 "loop": {"index": index + 1, "index0": index,
                                          "first": index == 0, "last": index == len(values) - 1}}
                        visit(node[3], local)
        visit(self._nodes, scope)
        return "".join(output)


def render(source: str, context: dict, **options) -> str:
    return Template(source).render(context, **options)


EXPORTS = {"Template": Template, "TemplateError": TemplateError, "render": render}


def main() -> int:
    import pytest

    result = pytest.main([str(Path(__file__).resolve().parents[2] / "tests" / "v02" /
                              "test_whisp_323_template.py"), "-q", "-s"])
    if result == 0:
        print("WHISP-323 PASS: escaped variables, nested conditions/loops and bounded data-only rendering")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
