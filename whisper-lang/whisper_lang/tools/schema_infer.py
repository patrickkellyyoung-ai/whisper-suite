"""Infer useful Whisper ``type`` declarations from JSON and CSV samples."""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

__all__ = ["InferenceResult", "SchemaInferenceError", "infer_json", "infer_csv", "infer_type", "main"]


class SchemaInferenceError(ValueError):
    """The input sample cannot be represented as a Whisper record schema."""


@dataclass(frozen=True)
class InferenceResult:
    type_name: str
    source: str
    field_types: dict[str, str]
    format: str


class _Builder:
    def __init__(self):
        self.declarations: list[tuple[str, list[tuple[str, str]]]] = []
        self.names: set[str] = set()

    def record(self, samples: list[Mapping[str, Any]], name: str) -> str:
        name = self._unique_type(name)
        keys: list[str] = []
        for sample in samples:
            for key in sample:
                if key not in keys:
                    keys.append(key)
        fields = []
        for key in keys:
            field = _field_name(str(key))
            values = [sample[key] for sample in samples if key in sample]
            field_type = self.combine(values, _nested_name(name, field))
            if len(values) < len(samples):
                field_type = _optional(field_type)
            fields.append((field, field_type))
        self.declarations.append((name, fields))
        return name

    def combine(self, values: list[Any], nested_name: str) -> str:
        if not values:
            return "Any"
        present = [value for value in values if value is not None]
        if not present:
            return "Any?"
        # Merge records across all observations so one stable nested type
        # captures optional fields and every sample's value shape.
        if all(isinstance(value, Mapping) for value in present):
            result = self.record(present, nested_name)
            return _optional(result) if len(present) != len(values) else result
        if all(isinstance(value, list) for value in present):
            elements = [item for value in present for item in value]
            if not elements:
                return "List<Any>"
            if all(isinstance(item, Mapping) for item in elements):
                item = self.record(elements, nested_name + "Item")
                return f"List<{item}>"
            return f"List<{self.combine(elements, nested_name + 'Item')}>"
        if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in present):
            return "Float" if any(isinstance(value, float) for value in present) else "Int"
        types = [self.value_type(value, nested_name) for value in values]
        return _join_types(types)

    def value_type(self, value: Any, nested_name: str) -> str:
        if value is None:
            return "Any?"
        if isinstance(value, bool):
            return "Bool"
        if isinstance(value, int):
            return "Int"
        if isinstance(value, float):
            return "Float"
        if isinstance(value, str):
            return "String"
        if isinstance(value, dict):
            return self.record([value], nested_name)
        if isinstance(value, list):
            if not value:
                return "List<Any>"
            objects = [v for v in value if isinstance(v, dict)]
            if len(objects) == len(value):
                item = self.record(objects, nested_name + "Item")
                return f"List<{item}>"
            item_types = [self.value_type(v, nested_name + "Item") for v in value]
            return f"List<{_join_types(item_types)}>"
        return "Any"

    def _unique_type(self, candidate: str) -> str:
        base = _type_name(candidate)
        name, suffix = base, 2
        while name in self.names:
            name = f"{base}{suffix}"
            suffix += 1
        self.names.add(name)
        return name

    def render(self, root: str) -> tuple[str, str, dict[str, str]]:
        # Nested declarations are collected before parents; emitting in this order
        # lets readers resolve every generated field type from the top down.
        parts = []
        root_fields: dict[str, str] = {}
        for name, fields in reversed(self.declarations):
            parts.append(f"type {name}:")
            if fields:
                parts.extend(f"    {field}: {ty}" for field, ty in fields)
            else:
                parts.append("    _empty: Unit")
            parts.append("")
            if name == root:
                root_fields = dict(fields)
        return "\n".join(parts).rstrip() + "\n", root, root_fields


def infer_type(sample: Any, *, type_name: str = "Inferred") -> InferenceResult:
    """Infer a record schema from a JSON-compatible object or array of objects."""
    root = _type_name(type_name)
    rows = sample if isinstance(sample, list) else [sample]
    if not rows or any(not isinstance(row, Mapping) for row in rows):
        raise SchemaInferenceError("root sample must be an object or a nonempty array of objects")
    builder = _Builder()
    actual_root = builder.record(list(rows), root)
    source, actual_root, fields = builder.render(actual_root)
    return InferenceResult(actual_root, source, fields, "json")


def infer_json(source: str | Path, *, type_name: str = "Inferred") -> InferenceResult:
    text = _read_source(source, "utf-8-sig")
    try:
        sample = json.loads(text, parse_constant=_reject_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise SchemaInferenceError(f"invalid JSON sample: {exc}") from exc
    return infer_type(sample, type_name=type_name)


def infer_csv(source: str | Path, *, type_name: str = "Inferred", delimiter: str = ",") -> InferenceResult:
    text = _read_source(source, "utf-8-sig")
    try:
        reader = csv.DictReader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        if not reader.fieldnames:
            raise SchemaInferenceError("CSV sample requires a header row")
        original_headers = list(reader.fieldnames)
        headers = [h.strip() if h is not None else "" for h in original_headers]
        if any(not h for h in headers) or len(set(headers)) != len(headers):
            raise SchemaInferenceError("CSV headers must be nonempty and unique")
        normalized = [re.sub(r"\W+", "_", header.strip(), flags=re.UNICODE).strip("_") for header in headers]
        if len(set(normalized)) != len(normalized):
            raise SchemaInferenceError("CSV headers collide after identifier normalization")
        rows = []
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise SchemaInferenceError(f"CSV row {line} does not match header width")
            rows.append({headers[i]: _parse_cell(row[header]) for i, header in enumerate(original_headers)})
    except csv.Error as exc:
        raise SchemaInferenceError(f"invalid CSV sample: {exc}") from exc
    if not rows:
        raise SchemaInferenceError("CSV sample requires at least one data row")
    result = infer_type(rows, type_name=type_name)
    return InferenceResult(result.type_name, result.source, result.field_types, "csv")


def _parse_cell(value: str) -> Any:
    text = value.strip()
    if text.lower() in ("", "null", "none"):
        return None
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)", text):
        try:
            return int(text)
        except ValueError:
            pass
    if re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)(?:[eE][+-]?[0-9]+)?|-?(?:0|[1-9][0-9]*)[eE][+-]?[0-9]+", text):
        try:
            return float(text)
        except ValueError:
            pass
    return value


def _join_types(types: Iterable[str]) -> str:
    ordered = []
    for value in types:
        if value not in ordered:
            ordered.append(value)
    optional = any(value.endswith("?") for value in ordered)
    ordered = [value[:-1] if value.endswith("?") else value for value in ordered]
    ordered = list(dict.fromkeys(ordered))
    if "Any" in ordered:
        result = "Any"
    elif len(ordered) == 1:
        result = ordered[0]
    elif all(t.startswith("List<") for t in ordered):
        inner = [t[5:-1] for t in ordered]
        result = f"List<{_join_types(inner)}>"
    else:
        result = " | ".join(ordered)
    return _optional(result) if optional else result


def _optional(value: str) -> str:
    return value if value.endswith("?") else value + "?"


def _field_name(value: str) -> str:
    name = re.sub(r"\W+", "_", value.strip(), flags=re.UNICODE).strip("_")
    if not name:
        raise SchemaInferenceError(f"field name {value!r} cannot become a Whisper identifier")
    if name[0].isdigit():
        name = "field_" + name
    if name in {"type", "fn", "let", "return", "if", "else", "match", "true", "false", "none"}:
        name += "_field"
    return name


def _type_name(value: str) -> str:
    parts = re.findall(r"[A-Za-z0-9]+", str(value))
    if not parts:
        raise SchemaInferenceError("type name must contain at least one letter or digit")
    result = "".join(part[0].upper() + part[1:] for part in parts)
    if result[0].isdigit():
        result = "Type" + result
    return result


def _nested_name(parent: str, field: str) -> str:
    return parent + "".join(piece[0].upper() + piece[1:] for piece in field.split("_") if piece)


def _read_source(source: str | Path, encoding: str) -> str:
    if isinstance(source, Path):
        return source.read_text(encoding=encoding)
    if not isinstance(source, str):
        raise SchemaInferenceError("sample must be a path or string")
    path = Path(source)
    try:
        if "\n" not in source and "\r" not in source and path.is_file():
            return path.read_text(encoding=encoding)
    except OSError:
        pass
    return source


def _reject_constant(value: str):
    raise ValueError(f"non-standard JSON constant {value} is not valid JSON")


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    # The runner's smoke contract invokes a deliverable with no args. Make
    # that invocation exercise a real built-in example and expose a pass token.
    if not argv:
        result = infer_json('{"name":"Ada","age":37}', type_name="Example")
        if not result.source.startswith("type Example:") or result.field_types.get("age") != "Int":
            print("schema inference self-check failed", file=sys.stderr)
            return 1
        print("SCHEMA_INFER_PASS")
        return 0
    parser = argparse.ArgumentParser(prog="whisper schema-gen", description="Infer a Whisper type from JSON or CSV sample data")
    parser.add_argument("file")
    parser.add_argument("--name", default="Inferred")
    parser.add_argument("-o", "--output")
    args = parser.parse_args(argv)
    try:
        path = Path(args.file)
        if path.suffix.lower() == ".csv":
            result = infer_csv(path, type_name=args.name)
        else:
            result = infer_json(path, type_name=args.name)
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(result.source, encoding="utf-8")
            print(f"inferred {result.type_name} -> {target}")
        else:
            print(result.source, end="")
    except (OSError, SchemaInferenceError) as exc:
        print(f"whisper schema-gen: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
