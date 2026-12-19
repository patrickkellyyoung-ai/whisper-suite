"""List/Map comprehensions, negative indexing, slicing, and spread literals for Whisper v0.2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")
U = TypeVar("U")
K = TypeVar("K")
V = TypeVar("V")


@dataclass(frozen=True)
class Spread:
    """Marker wrapper for `...expr` spread elements in list or map literals."""

    value: Any


def eval_list_comprehension(
    iterable: Iterable[T],
    transform_fn: Callable[[T], U],
    filter_fn: Optional[Callable[[T], bool]] = None,
) -> List[U]:
    """Evaluate `[transform(x) for x in iterable if filter(x)]`."""
    out: List[U] = []
    for item in iterable:
        if filter_fn is None or filter_fn(item):
            out.append(transform_fn(item))
    return out


def eval_map_comprehension(
    iterable: Iterable[T],
    key_fn: Callable[[T], K],
    val_fn: Callable[[T], V],
    filter_fn: Optional[Callable[[T], bool]] = None,
) -> Dict[K, V]:
    """Evaluate `{key(x): val(x) for x in iterable if filter(x)}`."""
    out: Dict[K, V] = {}
    for item in iterable:
        if filter_fn is None or filter_fn(item):
            out[key_fn(item)] = val_fn(item)
    return out


def index_seq(seq: Sequence[T], idx: int) -> T:
    """Index a sequence with support for negative indices."""
    n = len(seq)
    resolved = idx if idx >= 0 else n + idx
    if resolved < 0 or resolved >= n:
        raise IndexError(f"Sequence index {idx} out of range for length {n}")
    return seq[resolved]


def slice_seq(
    seq: Sequence[T],
    start: Optional[int] = None,
    stop: Optional[int] = None,
    step: Optional[int] = None,
) -> List[T]:
    """Slice a sequence (`xs[start:stop:step]`) supporting negative bounds."""
    if step == 0:
        raise ValueError("Slice step cannot be zero")
    return list(seq[slice(start, stop, step)])


def expand_list_spread(items: Sequence[Any]) -> List[Any]:
    """Expand `[a, ...xs, b]` list literals."""
    out: List[Any] = []
    for item in items:
        if isinstance(item, Spread):
            if not isinstance(item.value, Iterable) or isinstance(item.value, (str, bytes, Mapping)):
                raise TypeError(f"Cannot spread non-sequence value into list: {type(item.value).__name__}")
            out.extend(item.value)
        else:
            out.append(item)
    return out


def expand_map_spread(entries: Sequence[Tuple[Any, Any] | Spread]) -> Dict[Any, Any]:
    """Expand `{k: v, ...other}` map literals with left-to-right override."""
    out: Dict[Any, Any] = {}
    for entry in entries:
        if isinstance(entry, Spread):
            if not isinstance(entry.value, Mapping):
                raise TypeError(f"Cannot spread non-mapping value into map: {type(entry.value).__name__}")
            out.update(entry.value)
        else:
            k, v = entry
            out[k] = v
    return out
