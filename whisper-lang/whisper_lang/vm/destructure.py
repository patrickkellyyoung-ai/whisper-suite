"""WHISP-213: Destructuring assignments (tuples, lists & structs)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple


class DestructureError(ValueError):
    """Raised when a destructuring pattern does not match the runtime value."""


def destructure_tuple(names: Sequence[str], value: Tuple[Any, ...] | List[Any]) -> Dict[str, Any]:
    if not isinstance(value, (tuple, list)):
        raise DestructureError(f"Expected tuple/sequence, got {type(value).__name__}")
    if len(names) != len(value):
        raise DestructureError(f"Tuple arity mismatch: expected {len(names)}, got {len(value)}")
    return dict(zip(names, value))


def destructure_list(
    head_names: Sequence[str], rest_name: str | None, value: Sequence[Any]
) -> Dict[str, Any]:
    if not isinstance(value, (list, tuple)):
        raise DestructureError(f"Expected list, got {type(value).__name__}")
    if rest_name is None:
        if len(value) != len(head_names):
            raise DestructureError(f"List length mismatch: expected {len(head_names)}, got {len(value)}")
        return dict(zip(head_names, value))
    if len(value) < len(head_names):
        raise DestructureError(f"List too short: expected at least {len(head_names)}, got {len(value)}")
    bindings = dict(zip(head_names, value[: len(head_names)]))
    bindings[rest_name] = list(value[len(head_names) :])
    return bindings


def destructure_struct(field_names: Sequence[str], value: Any) -> Dict[str, Any]:
    bindings: Dict[str, Any] = {}
    for field in field_names:
        if isinstance(value, dict):
            if field not in value:
                raise DestructureError(f"Missing struct field '{field}'")
            bindings[field] = value[field]
        elif hasattr(value, field):
            bindings[field] = getattr(value, field)
        else:
            raise DestructureError(f"Missing struct field '{field}'")
    return bindings
