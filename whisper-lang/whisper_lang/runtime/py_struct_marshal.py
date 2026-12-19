"""WHISP-401: zero-copy Whisper Struct <-> Python dataclass/dict marshaler v2.

Schemas are derived from Python dataclasses (field order + annotations
+ defaults). Conversion to a VM ``Struct`` shares immutable leaves by
reference — ints, floats, bools, strs and bytes are the *same objects*
on both sides, and list elements are shared, never re-boxed — while
the struct skeleton itself is rebuilt. Pass ``deep=True`` for a full
container copy instead. Nested dataclasses/dicts become nested
structs; ``list[T]``/``Optional[T]`` annotations are validated, cycles
are rejected, and unknown/missing fields fail with typed errors
(defaults from the dataclass fill gaps when unmarshalling).
"""
from __future__ import annotations

import dataclasses
import types as _types
from typing import Any, Union, get_args, get_origin, get_type_hints

from whisper_lang.vm.values import Bool, Float, Int, List as WListValue, Str, Struct


class StructMarshalError(TypeError):
    pass


# -- schema ----------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class FieldSpec:
    name: str
    hint: Any
    has_default: bool
    default: Any = None


@dataclasses.dataclass(frozen=True)
class StructSchema:
    name: str
    cls: type | None
    fields: tuple  # tuple[FieldSpec, ...]

    def field(self, name: str) -> FieldSpec | None:
        for f in self.fields:
            if f.name == name:
                return f
        return None


def schema_for(cls: type) -> StructSchema:
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise StructMarshalError(f"schema_for expects a dataclass type, got {cls!r}")
    try:
        hints = get_type_hints(cls)
    except Exception:
        hints = {f.name: f.type for f in dataclasses.fields(cls)}
    specs = []
    for f in dataclasses.fields(cls):
        has_default = f.default is not dataclasses.MISSING or \
            f.default_factory is not dataclasses.MISSING  # type: ignore[attr-defined]
        default = f.default if f.default is not dataclasses.MISSING else None
        specs.append(FieldSpec(f.name, hints.get(f.name, Any), has_default, default))
    return StructSchema(cls.__name__, cls, tuple(specs))


def schema_for_dict(name: str, sample: dict) -> StructSchema:
    """Infer a schema from a dict sample (types from current values)."""
    specs = tuple(FieldSpec(k, type(v), True, v) for k, v in sample.items())
    return StructSchema(name, None, specs)


# -- leaf boxing (shared by reference: zero-copy) ----------------------------------

_SCALARS = (bool, int, float, str, bytes)


def _box(value, hint, path: str, deep: bool, seen: set):
    if value is None:
        return None
    origin = get_origin(hint)
    union_args = get_args(hint) if origin is Union or isinstance(hint, _types.UnionType) else ()
    if union_args:
        errors = []
        for arg in union_args:
            if arg is type(None):
                continue
            try:
                return _box(value, arg, path, deep, seen)
            except StructMarshalError as exc:
                errors.append(str(exc))
        raise StructMarshalError(f"{path}: {value!r} matches no union arm ({errors})")
    if hint is bool or isinstance(value, bool) and hint in (bool, Any):
        if not isinstance(value, bool):
            raise StructMarshalError(f"{path}: expected bool, got {type(value).__name__}")
        return Bool(value) if deep else value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _object_to_struct(value, deep, seen, path)
    if isinstance(value, dict):
        if _is_struct_hint(hint):
            return _dict_to_struct(value, hint, deep, seen, path)
        marker = id(value)
        if marker in seen:
            raise StructMarshalError(f"{path}: cycle detected in container")
        seen.add(marker)
        try:
            return {k: _box(v, Any, f"{path}.{k}", deep, seen) for k, v in value.items()}
        finally:
            seen.discard(marker)
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in seen:
            raise StructMarshalError(f"{path}: cycle detected in container")
        elem_hint = get_args(hint)[0] if origin in (list, tuple) and get_args(hint) else Any
        seen.add(marker)
        try:
            boxed = tuple(_box(v, elem_hint, f"{path}[]", deep, seen) for v in value)
        finally:
            seen.discard(marker)
        return WListValue(boxed) if deep else boxed
    if isinstance(value, bool):
        raise StructMarshalError(
            f"{path}: expected {getattr(hint, '__name__', hint)}, got bool")
    if hint is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise StructMarshalError(f"{path}: expected int, got {type(value).__name__}")
        return Int(value) if deep else value
    if hint is float:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise StructMarshalError(f"{path}: expected float, got {type(value).__name__}")
        return Float(float(value)) if deep else value
    if hint is str:
        if not isinstance(value, str):
            raise StructMarshalError(f"{path}: expected str, got {type(value).__name__}")
        return Str(value) if deep else value
    if hint is bytes:
        if not isinstance(value, (bytes, bytearray)):
            raise StructMarshalError(f"{path}: expected bytes, got {type(value).__name__}")
        return bytes(value) if deep else value
    if isinstance(value, _SCALARS):
        return value  # Any-typed scalar leaf: shared as-is
    raise StructMarshalError(f"{path}: unsupported value type {type(value).__name__}")


def _is_struct_hint(hint) -> bool:
    return isinstance(hint, type) and dataclasses.is_dataclass(hint)


def _dict_to_struct(value: dict, hint, deep: bool, seen: set, path: str) -> Struct:
    name = hint.__name__ if _is_struct_hint(hint) else "Struct"
    schema = schema_for(hint) if _is_struct_hint(hint) else schema_for_dict(name or "Struct", value)
    return _mapping_to_struct(value, schema, deep, seen, path)


def _mapping_to_struct(mapping: dict, schema: StructSchema, deep: bool,
                       seen: set, path: str) -> Struct:
    marker = id(mapping)
    if marker in seen:
        raise StructMarshalError(f"{path}: cycle detected in mapping")
    known = {f.name for f in schema.fields}
    extra = [k for k in mapping if k not in known]
    if extra and schema.cls is not None:
        raise StructMarshalError(f"{path}: unknown field(s) {extra} for {schema.name}")
    seen.add(marker)
    try:
        fields = []
        for spec in schema.fields:
            if spec.name in mapping:
                raw = mapping[spec.name]
            elif spec.has_default:
                raw = spec.default
            else:
                raise StructMarshalError(f"{path}: missing required field {spec.name!r}")
            fields.append((spec.name, _box(raw, spec.hint, f"{path}.{spec.name}", deep, seen)))
        return Struct(schema.name, tuple(fields))
    finally:
        seen.discard(marker)


def _object_to_struct(obj, deep: bool, seen: set, path: str) -> Struct:
    schema = schema_for(type(obj))
    mapping = {f.name: getattr(obj, f.name) for f in schema.fields}
    return _mapping_to_struct(mapping, schema, deep, seen, path)


# -- public conversion --------------------------------------------------------------

def to_struct(value, schema: StructSchema | None = None, *, deep: bool = False) -> Struct:
    """Dataclass instance or dict -> VM Struct (leaves shared unless deep)."""
    if isinstance(value, Struct):
        return value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _object_to_struct(value, deep, set(), "$")
    if isinstance(value, dict):
        if schema is None:
            schema = schema_for_dict("Struct", value)
        return _mapping_to_struct(value, schema, deep, set(), "$")
    raise StructMarshalError(
        f"to_struct expects a dataclass instance or dict, got {type(value).__name__}")


def to_dataclass(struct: Struct, cls: type, *, strict: bool = True):
    """VM Struct -> instance of dataclass ``cls`` (defaults fill gaps)."""
    if not (isinstance(cls, type) and dataclasses.is_dataclass(cls)):
        raise StructMarshalError(f"to_dataclass expects a dataclass type, got {cls!r}")
    schema = schema_for(cls)
    return cls(**_struct_to_kwargs(struct, schema, strict, "$"))


def to_dict(struct: Struct, schema: StructSchema | None = None) -> dict:
    """VM Struct -> plain dict (nested structs become dicts recursively)."""
    if schema is None:
        fields = dict(struct.fields)
        return {k: _unbox(v, Any, f"$.{k}") for k, v in fields.items()}
    return _struct_to_kwargs(struct, schema, strict=False, path="$",
                             build_dataclasses=False)


def _unbox(value, hint, path: str):
    if isinstance(value, Struct):
        return {k: _unbox(v, Any, f"{path}.{k}") for k, v in value.fields}
    if isinstance(value, WListValue):
        return [_unbox(v, Any, f"{path}[]") for v in value.items]
    if isinstance(value, tuple):
        return [_unbox(v, Any, f"{path}[]") for v in value]
    if isinstance(value, dict):
        return {k: _unbox(v, Any, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, Int):
        return value.n
    if isinstance(value, Float):
        return value.n
    if isinstance(value, Bool):
        return value.n
    if isinstance(value, Str):
        return value.text
    return value  # zero-copy leaves pass straight through


def _struct_to_kwargs(struct: Struct, schema: StructSchema, strict: bool, path: str,
                      build_dataclasses: bool = True) -> dict:
    values = dict(struct.fields)
    known = {f.name for f in schema.fields}
    extra = [k for k in values if k not in known]
    if extra and strict:
        raise StructMarshalError(f"{path}: unexpected field(s) {extra} for {schema.name}")
    kwargs = {}
    for spec in schema.fields:
        if spec.name in values:
            kwargs[spec.name] = _unbox_typed(values[spec.name], spec.hint,
                                              f"{path}.{spec.name}", strict,
                                              build_dataclasses)
        elif not spec.has_default:
            raise StructMarshalError(f"{path}: missing field {spec.name!r} for {schema.name}")
    return kwargs


def _unbox_typed(value, hint, path: str, strict: bool,
                 build_dataclasses: bool = True):
    origin = get_origin(hint)
    if origin is Union or isinstance(hint, _types.UnionType):
        if value is None:
            return None
        for arg in get_args(hint):
            if arg is type(None):
                continue
            if isinstance(value, Struct) and _is_struct_hint(arg):
                if not build_dataclasses:
                    return _unbox(value, hint, path)
                schema = schema_for(arg)
                return arg(**_struct_to_kwargs(value, schema, strict, path))
            if isinstance(value, (WListValue, tuple)) and \
                    get_origin(arg) in (list, tuple):
                return _unbox_typed(value, arg, path, strict, build_dataclasses)
        return _unbox(value, hint, path)
    if isinstance(value, Struct) and _is_struct_hint(hint):
        if not build_dataclasses:
            return _unbox(value, hint, path)
        schema = schema_for(hint)
        return hint(**_struct_to_kwargs(value, schema, strict, path))
    if isinstance(value, WListValue) or isinstance(value, tuple):
        elem = get_args(hint)[0] if get_origin(hint) in (list, tuple) and get_args(hint) else Any
        items = value.items if isinstance(value, WListValue) else value
        return [_unbox_typed(v, elem, f"{path}[]", strict, build_dataclasses) for v in items]
    return _unbox(value, hint, path)


def struct_field(struct: Struct, name: str):
    for key, value in struct.fields:
        if key == name:
            return value
    raise StructMarshalError(f"struct {struct.name} has no field {name!r}")
