"""WHISP-322: std.validate - declarative dict/JSON validation returning Result.

Validate dicts (or JSON text) against typed field rules and return the
shared stdlib ``Result`` type (``whisper_lang.stdlib.fs.Ok``/``Err``):

>>> schema = {
...     "age":   {"type": "int", "min": 0, "max": 150, "required": True},
...     "email": {"type": "str", "email": True},
...     "name":  "str",
... }
>>> validate({"age": 30, "email": "a@b.co", "name": "Ada"}, schema)  # Ok(...)
>>> validate({"age": -1}, schema)                                     # Err(ValidationError(...))
... # error lists one FieldError per problem: age:min, email:required, ...

Rules (a rule is a dict, a shorthand type string, or a ``FieldRule``):
    type        int | float | str | bool | list | dict | any
                (bool is never accepted as int/float; float accepts int)
    required    missing field is an error (default True)
    default     value substituted when the field is missing
    min / max   numeric bound for numbers, length bound for str/list/dict
    min_length / max_length, also as `min_len` / `max_len`
    regex       full-match pattern (alias `pattern`)
    email       True to require a plausible email address
    choices     allowed values (alias `in` / `enum`)
    fields      nested schema for dict values
    items       per-element rule for list values
    allow_none  accept an explicit None (default False)

Unknown payload fields are governed by ``unknown=``: "ignore" (default,
passed through into the cleaned dict), "strip", or "error".
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field as _dc_field
from typing import Any, Union

from whisper_lang.stdlib.fs import Err, FsError, Ok

__all__ = [
    "FieldRule", "FieldError", "ValidationError", "Result",
    "validate", "validate_json", "validate_or_errors", "is_email",
    "RULE", "Schema",
]

EmailRe = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

_TYPES = ("int", "float", "str", "bool", "list", "dict", "any")


def is_email(value: Any) -> bool:
    return isinstance(value, str) and bool(EmailRe.fullmatch(value.strip()))


@dataclass(frozen=True)
class FieldError:
    field: str
    code: str
    message: str

    def __str__(self) -> str:
        return f"{self.field}: {self.message} ({self.code})"


@dataclass(frozen=True)
class ValidationError:
    """Err payload: every field problem found, in schema order."""

    errors: tuple = ()

    @property
    def fields(self) -> tuple:
        return tuple(e.field for e in self.errors)

    @property
    def message(self) -> str:
        body = "; ".join(str(e) for e in self.errors)
        return f"validation failed ({len(self.errors)} error(s)): {body}"

    def __str__(self) -> str:
        return self.message


@dataclass(frozen=True)
class FieldRule:
    type: str = "any"
    required: bool = True
    default: Any = None
    has_default: bool = False
    min: Any = None
    max: Any = None
    min_length: Any = None
    max_length: Any = None
    regex: Any = None
    email: bool = False
    choices: Any = None
    fields: Any = None
    items: Any = None
    allow_none: bool = False


RULE = Union[str, dict, FieldRule]
Schema = dict  # field name -> RULE


def _coerce_rule(rule: RULE, fname: str) -> FieldRule:
    if isinstance(rule, FieldRule):
        return rule
    if isinstance(rule, str):
        if rule not in _TYPES:
            raise ValueError(f"field {fname!r}: unknown type shorthand {rule!r}")
        return FieldRule(type=rule)
    if isinstance(rule, dict):
        spec = dict(rule)
        ty = spec.pop("type", "any")
        if ty not in _TYPES:
            raise ValueError(f"field {fname!r}: unknown type {ty!r}")
        regex = spec.pop("regex", None) or spec.pop("pattern", None)
        choices = spec.pop("choices", None)
        if choices is None:
            choices = spec.pop("in", None)
        if choices is None:
            choices = spec.pop("enum", None)
        return FieldRule(
            type=ty,
            required=bool(spec.pop("required", True)),
            default=spec.pop("default", None),
            has_default="default" in rule,
            min=spec.pop("min", None),
            max=spec.pop("max", None),
            min_length=spec.pop("min_length", spec.pop("min_len", None)),
            max_length=spec.pop("max_length", spec.pop("max_len", None)),
            regex=regex,
            email=bool(spec.pop("email", False)),
            choices=choices,
            fields=spec.pop("fields", None),
            items=spec.pop("items", None),
            allow_none=bool(spec.pop("allow_none", False)),
        )
    raise TypeError(f"field {fname!r}: rule must be str, dict, or FieldRule, got {type(rule).__name__}")


def _type_ok(value: Any, ty: str) -> bool:
    if ty == "any":
        return True
    if ty == "bool":
        return isinstance(value, bool)
    if ty == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if ty == "float":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if ty == "str":
        return isinstance(value, str)
    if ty == "list":
        return isinstance(value, list)
    if ty == "dict":
        return isinstance(value, dict)
    return False


def _check_value(fname: str, value: Any, rule: FieldRule,
                 errors: list, unknown: str) -> Any:
    """Validate one present value; append errors; return cleaned value."""
    if value is None:
        if rule.allow_none:
            return None
        errors.append(FieldError(fname, "none", "must not be null"))
        return value
    if not _type_ok(value, rule.type):
        errors.append(FieldError(fname, "type",
                                 f"expected {rule.type}, got {type(value).__name__}"))
        return value

    cleaned = float(value) if rule.type == "float" and isinstance(value, int) else value

    # length bounds (explicit, or min/max on sized values)
    lo, hi = rule.min_length, rule.max_length
    sized = isinstance(cleaned, (str, list, dict))
    if sized:
        if lo is None:
            lo = rule.min
        if hi is None:
            hi = rule.max
        if lo is not None and len(cleaned) < lo:
            errors.append(FieldError(fname, "min_length", f"length must be >= {lo}"))
        if hi is not None and len(cleaned) > hi:
            errors.append(FieldError(fname, "max_length", f"length must be <= {hi}"))
    elif isinstance(cleaned, (int, float)) and not isinstance(cleaned, bool):
        if rule.min is not None and cleaned < rule.min:
            errors.append(FieldError(fname, "min", f"must be >= {rule.min}"))
        if rule.max is not None and cleaned > rule.max:
            errors.append(FieldError(fname, "max", f"must be <= {rule.max}"))

    if rule.regex is not None:
        if not isinstance(cleaned, str) or not re.fullmatch(rule.regex, cleaned):
            errors.append(FieldError(fname, "regex", f"must match /{rule.regex}/"))
    if rule.email and not is_email(cleaned):
        errors.append(FieldError(fname, "email", "must be a valid email address"))
    if rule.choices is not None and cleaned not in rule.choices:
        errors.append(FieldError(fname, "choice", f"must be one of {list(rule.choices)!r}"))

    if rule.fields is not None and isinstance(cleaned, dict):
        sub_errors: list = []
        sub_cleaned = _validate_dict(cleaned, rule.fields, sub_errors, unknown)
        for e in sub_errors:
            errors.append(FieldError(f"{fname}.{e.field}", e.code, e.message))
        cleaned = sub_cleaned
    if rule.items is not None and isinstance(cleaned, list):
        item_rule = _coerce_rule(rule.items, fname + "[]")
        out = []
        for idx, item in enumerate(cleaned):
            out.append(_check_value(f"{fname}[{idx}]", item, item_rule, errors, unknown))
        cleaned = out
    return cleaned


def _validate_dict(data: dict, schema: Schema, errors: list, unknown: str) -> dict:
    cleaned: dict = {}
    for fname, raw_rule in schema.items():
        rule = _coerce_rule(raw_rule, fname)
        if fname not in data:
            if rule.has_default:
                cleaned[fname] = rule.default
            elif rule.required:
                errors.append(FieldError(fname, "required", "field is required"))
            continue
        cleaned[fname] = _check_value(fname, data[fname], rule, errors, unknown)
    for key in data:
        if key not in schema:
            if unknown == "error":
                errors.append(FieldError(key, "unknown", "unknown field"))
            elif unknown == "ignore":
                cleaned[key] = data[key]
            # "strip": drop silently
    return cleaned


def validate_or_errors(data: Any, schema: Schema, unknown: str = "ignore"):
    """Return ``(cleaned_or_None, [FieldError, ...])`` - never raises on bad data."""
    if unknown not in ("ignore", "strip", "error"):
        raise ValueError(f"unknown must be ignore/strip/error, got {unknown!r}")
    if not isinstance(data, dict):
        return None, [FieldError("<root>", "type",
                                 f"expected dict payload, got {type(data).__name__}")]
    errors: list = []
    cleaned = _validate_dict(data, schema, errors, unknown)
    return (None if errors else cleaned), errors


def validate(data: Any, schema: Schema, unknown: str = "ignore"):
    """Validate ``data`` against ``schema``.

    Returns ``Ok(cleaned)`` on success or ``Err(ValidationError)`` whose
    ``errors`` tuple lists one :class:`FieldError` per problem.
    """
    cleaned, errors = validate_or_errors(data, schema, unknown=unknown)
    if errors:
        return Err(ValidationError(tuple(errors)))
    return Ok(cleaned)


def validate_json(text: str, schema: Schema, unknown: str = "ignore"):
    """Parse JSON text then validate. Bad JSON is ``Err(FsError('EJSON', ...))``."""
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError) as exc:
        return Err(FsError("EJSON", f"invalid JSON: {exc}"))
    if not isinstance(data, dict):
        return Err(ValidationError((FieldError(
            "<root>", "type", f"expected JSON object, got {type(data).__name__}"),)))
    return validate(data, schema, unknown=unknown)
