"""WHISP-555: std.ui auto-forms - ``ui.form_for(Person)`` from any struct.

Generates a labeled ``<form>`` (as ``std.ui`` VNodes) from a Whisper
``type`` struct declaration, a dataclass, or a plain dict spec, and
parses submissions back into typed values through the shared stdlib
``Result`` type:

>>> form = form_for(Person)                    # dataclass or type decl
>>> result = parse_submission(Person, {"name": "Ada", "age": "30"})
... result.value                               # {"name": "Ada", "age": 30, ...}

Field kinds: int/float -> number inputs, bool -> checkbox, str ->
text, enums -> ``<select>`` of variants, ``List[T]`` -> comma-split
text parsed back to ``[T]``, ``Map`` -> JSON textarea.  ``T?`` /
``Optional[T]`` fields are optional; everything else is required
unless a spec rule says otherwise.  Unchecked checkboxes (absent from
submitted data) parse as ``False``.
"""
from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Optional

from whisper_lang.stdlib.fs import Err, Ok
from whisper_lang.stdlib.validate_lib import FieldError, ValidationError
from whisper_lang.ui.core import VNode, h, render_html

__all__ = ["form_for", "form_html", "parse_submission", "FieldSpec"]


def _humanize(name: str) -> str:
    return " ".join(w.capitalize() for w in re.split(r"[_\s]+", name) if w)


class FieldSpec:
    __slots__ = ("name", "kind", "required", "choices", "default", "item_kind", "label")

    def __init__(self, name, kind, required=True, choices=(), default=None,
                 item_kind=None, label=None):
        self.name = name
        self.kind = kind                # int|float|bool|str|enum|list|map|json
        self.required = required
        self.choices = tuple(choices)
        self.default = default
        self.item_kind = item_kind
        self.label = label or _humanize(name)

    def __repr__(self):
        return f"FieldSpec({self.name!r}:{self.kind}{'?' if not self.required else ''})"


def _kind_of(type_name: str, enums: dict) -> tuple:
    """(kind, item_kind, choices, optional) for a Whisper type name."""
    t = str(type_name).strip()
    optional = False
    if t.endswith("?"):
        optional = True
        t = t[:-1].strip()
    low = t.lower()
    if low.startswith("optional[") and t.endswith("]"):
        optional = True
        t = t[len("optional["):-1].strip()
        low = t.lower()
    if low in ("int", "integer"):
        return "int", None, (), optional
    if low in ("float", "double", "number"):
        return "float", None, (), optional
    if low == "bool" or low == "boolean":
        return "bool", None, (), optional
    if low in ("str", "string", "text"):
        return "str", None, (), optional
    m = re.fullmatch(r"(?:List|Array)\[(.+)\]", t, re.I)
    if m:
        ik, _, _, _ = _kind_of(m.group(1), enums)
        return "list", (ik if ik != "list" else "str"), (), optional
    if re.fullmatch(r"Map\[.+\]", t, re.I):
        return "map", None, (), optional
    if t in enums:
        return "enum", None, tuple(enums[t]), optional
    return "str", None, (), optional


def _spec_from_dict(spec: dict, enums: dict) -> list:
    fields = []
    for name, rule in spec.items():
        if isinstance(rule, dict):
            type_name = rule.get("type", "str")
            kind, ik, choices, opt = _kind_of(type_name, enums)
            if rule.get("choices"):
                kind, choices = "enum", tuple(rule["choices"])
            fields.append(FieldSpec(
                name, kind,
                required=bool(rule.get("required", not opt)),
                choices=choices,
                default=rule.get("default"),
                item_kind=ik,
                label=rule.get("label")))
        else:
            kind, ik, choices, opt = _kind_of(str(rule), enums)
            fields.append(FieldSpec(name, kind, required=not opt,
                                    choices=choices, item_kind=ik))
    return fields


def _spec_from_dataclass(cls) -> list:
    fields = []
    hints = {}
    try:
        from typing import get_type_hints
        hints = get_type_hints(cls)
    except Exception:
        hints = {}
    for f in dataclasses.fields(cls):
        ann = hints.get(f.name, f.type)
        type_name = getattr(ann, "__name__", str(ann))
        # resolve typing constructs by their repr
        if not isinstance(ann, str) and getattr(ann, "__origin__", None) is not None:
            origin = ann.__origin__
            args = getattr(ann, "__args__", ())
            origin_name = getattr(origin, "__name__", str(origin))
            if args:
                type_name = f"{origin_name}[{getattr(args[0], '__name__', str(args[0]))}]"
            else:
                type_name = origin_name
        kind, ik, choices, opt = _kind_of(type_name, {})
        if not isinstance(ann, str) and getattr(ann, "__origin__", None) is not None \
                and type(ann).__name__ == "UnionType":
            pass
        # Optional[X] via typing
        if type_name.startswith("Optional["):
            opt = True
        if f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            default = f.default_factory()  # type: ignore[misc]
            has_default = True
        elif f.default is not dataclasses.MISSING:
            default = f.default
            has_default = True
        else:
            default, has_default = None, False
        fields.append(FieldSpec(
            f.name, kind, required=not opt and not has_default,
            choices=choices, item_kind=ik, default=default))
    return fields


def _spec_from_source(source: str, struct_name: Optional[str]) -> list:
    from whisper_lang.frontend.unified_parser import parse_module
    module = parse_module(source)
    enums: dict = {}
    structs: dict = {}
    for item in module.items:
        tname = type(item).__name__
        if tname == "EnumDecl":
            enums[item.name] = [v.name for v in item.variants]
        elif tname == "StructDecl":
            structs[item.name] = item
    if struct_name is None:
        if not structs:
            raise ValueError("no struct/type declaration found in source")
        struct_name = next(iter(structs))
    if struct_name not in structs:
        raise ValueError(f"struct {struct_name!r} not found (have {sorted(structs)})")
    decl = structs[struct_name]
    fields = []
    for f in decl.fields:
        kind, ik, choices, opt = _kind_of(f.type or "str", enums)
        fields.append(FieldSpec(f.name, kind, required=not opt,
                                choices=choices, item_kind=ik))
    return fields


def _normalize_spec(spec) -> list:
    if isinstance(spec, dict):
        return _spec_from_dict(spec, {})
    if isinstance(spec, type) and dataclasses.is_dataclass(spec):
        return _spec_from_dataclass(spec)
    if isinstance(spec, tuple):
        source = spec[0]
        name = spec[1] if len(spec) > 1 else None
        return _spec_from_source(source, name)
    if isinstance(spec, str):
        return _spec_from_source(spec, None)
    # a StructDecl node from the unified parser
    if type(spec).__name__ == "StructDecl":
        fields = []
        for f in spec.fields:
            kind, ik, choices, opt = _kind_of(f.type or "str", {})
            fields.append(FieldSpec(f.name, kind, required=not opt,
                                    choices=choices, item_kind=ik))
        return fields
    raise TypeError(f"cannot build a form from spec of type {type(spec).__name__}")


# --------------------------------------------------------------------------
# form generation
# --------------------------------------------------------------------------
def _field_value(field: FieldSpec, values: dict):
    if values and field.name in values and values[field.name] is not None:
        return values[field.name]
    return field.default


def _input_for(field: FieldSpec, values: dict, form_name: str) -> VNode:
    fid = f"{form_name}-{field.name}"
    value = _field_value(field, values)
    common = {"id": fid, "name": field.name}
    if field.required:
        common["required"] = True
    if field.kind == "bool":
        props = dict(common, type="checkbox")
        if value:
            props["checked"] = True
        return h("input", props)
    if field.kind == "enum":
        options = []
        for choice in field.choices:
            attrs = {"value": choice}
            if value is not None and str(value) == choice:
                attrs["selected"] = True
            options.append(h("option", attrs, choice))
        return h("select", common, *options)
    if field.kind == "map":
        text = "" if value is None else json.dumps(value)
        return h("textarea", common, text)
    if field.kind == "list":
        if value is None:
            text = ""
        elif isinstance(value, (list, tuple)):
            text = ", ".join(str(v) for v in value)
        else:
            text = str(value)
        return h("input", dict(common, type="text", value=text))
    if field.kind in ("int", "float"):
        props = dict(common, type="number")
        if field.kind == "float":
            props["step"] = "any"
        if value is not None:
            props["value"] = value
        return h("input", props)
    props = dict(common, type="text")
    if value is not None:
        props["value"] = value
    return h("input", props)


def form_for(spec, values: Optional[dict] = None, form_name: str = "form",
             action: str = "", method: str = "post") -> VNode:
    """Build a <form> VNode tree from a struct/dataclass/dict spec."""
    fields = _normalize_spec(spec)
    rows = []
    for fld in fields:
        rows.append(h("div", {"className": "field"},
                      h("label", {"htmlFor": f"{form_name}-{fld.name}"}, fld.label),
                      _input_for(fld, values or {}, form_name)))
    rows.append(h("button", {"type": "submit"}, "Submit"))
    return h("form", {"id": form_name, "action": action, "method": method}, *rows)


def form_html(spec, values: Optional[dict] = None, **kw) -> str:
    return render_html(form_for(spec, values, **kw))


# --------------------------------------------------------------------------
# submission parsing
# --------------------------------------------------------------------------
def _coerce_scalar(kind: str, raw: str):
    if kind == "int":
        return int(raw.strip())
    if kind == "float":
        return float(raw.strip())
    if kind == "bool":
        return raw.strip().lower() in ("true", "1", "on", "yes")
    return raw


def parse_submission(spec, data: dict):
    """Parse submitted string data into typed values.

    Returns ``Ok(dict)`` or ``Err(ValidationError)`` listing every
    field problem (shared std.validate error types).
    """
    fields = _normalize_spec(spec)
    if not isinstance(data, dict):
        return Err(ValidationError((FieldError(
            "<root>", "type", f"expected form data dict, got {type(data).__name__}"),)))
    errors: list = []
    out: dict = {}
    for fld in fields:
        raw = data.get(fld.name)
        if fld.kind == "bool":
            # unchecked checkboxes are simply absent from form data
            out[fld.name] = raw is not None and str(raw).strip().lower() in \
                ("true", "1", "on", "yes")
            continue
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            if fld.default is not None:
                out[fld.name] = fld.default
            elif fld.required:
                errors.append(FieldError(fld.name, "required", "field is required"))
            continue
        raw_str = raw if isinstance(raw, str) else str(raw)
        try:
            if fld.kind == "list":
                items = [p.strip() for p in raw_str.split(",") if p.strip() != ""]
                out[fld.name] = [_coerce_scalar(fld.item_kind or "str", p) for p in items]
            elif fld.kind == "enum":
                if raw_str not in fld.choices:
                    errors.append(FieldError(
                        fld.name, "choice",
                        f"must be one of {list(fld.choices)!r}, got {raw_str!r}"))
                else:
                    out[fld.name] = raw_str
            elif fld.kind == "map":
                parsed = json.loads(raw_str)
                if not isinstance(parsed, dict):
                    raise ValueError("expected a JSON object")
                out[fld.name] = parsed
            elif fld.kind in ("int", "float"):
                out[fld.name] = _coerce_scalar(fld.kind, raw_str)
            else:
                out[fld.name] = raw_str
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(FieldError(fld.name, "type",
                                     f"cannot parse {raw_str!r} as {fld.kind}: {exc}"))
    if errors:
        return Err(ValidationError(tuple(errors)))
    return Ok(out)
