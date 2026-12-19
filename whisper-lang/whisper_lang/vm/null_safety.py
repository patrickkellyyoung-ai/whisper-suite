"""WHISP-218: Optional chaining `?.`, null-coalescing `??` & safe index `?[]`."""
from __future__ import annotations

from typing import Any


def safe_getattr(obj: Any, attr: str) -> Any:
    """Evaluate `obj?.attr`, returning None if obj is None or lacks attr."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(attr, None)
    return getattr(obj, attr, None)


def safe_index(obj: Any, index: Any) -> Any:
    """Evaluate `obj?[index]`, returning None if obj is None or index is out of bounds / missing."""
    if obj is None:
        return None
    try:
        return obj[index]
    except (KeyError, IndexError, TypeError):
        return None


def null_coalesce(value: Any, fallback: Any) -> Any:
    """Evaluate `value ?? fallback` (returns fallback only when value is None)."""
    return fallback if value is None else value


def eval_optional_chain(root: Any, steps: list[tuple[str, Any]], fallback: Any = None) -> Any:
    """Evaluate a sequence of `('attr', name)` or `('index', key)` steps, then `?? fallback`."""
    cur = root
    for kind, arg in steps:
        if cur is None:
            break
        if kind == "attr":
            cur = safe_getattr(cur, arg)
        elif kind == "index":
            cur = safe_index(cur, arg)
        else:
            raise ValueError(f"unknown optional chain step kind: {kind!r}")
    return null_coalesce(cur, fallback)
