"""WHISP-228: Built-in Set<T> & Tuple literal ergonomics & methods."""

from __future__ import annotations

from typing import Any, Dict, Generic, Iterable, Iterator, Optional, Tuple, TypeVar

T = TypeVar("T")


class WhisperSet(Generic[T]):
    """Ergonomic Set<T> with union, intersection, difference, and membership."""

    def __init__(self, items: Iterable[T] = ()) -> None:
        self._data: set[T] = set(items)

    def add(self, item: T) -> None:
        self._data.add(item)

    def remove(self, item: T) -> bool:
        if item in self._data:
            self._data.remove(item)
            return True
        return False

    def contains(self, item: T) -> bool:
        return item in self._data

    def union(self, other: "WhisperSet[T]") -> "WhisperSet[T]":
        return WhisperSet(self._data | other._data)

    def intersection(self, other: "WhisperSet[T]") -> "WhisperSet[T]":
        return WhisperSet(self._data & other._data)

    def difference(self, other: "WhisperSet[T]") -> "WhisperSet[T]":
        return WhisperSet(self._data - other._data)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[T]:
        return iter(self._data)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, WhisperSet):
            return self._data == other._data
        return False


class WhisperTuple:
    """Tuple supporting both positional indexing and optional named field access."""

    def __init__(self, values: Iterable[Any], names: Optional[Tuple[str, ...]] = None) -> None:
        self._values: Tuple[Any, ...] = tuple(values)
        self._names: Dict[str, int] = {}
        if names is not None:
            if len(names) != len(self._values):
                raise ValueError("Tuple names length must match values length")
            self._names = {name: idx for idx, name in enumerate(names)}

    def get(self, index: int) -> Any:
        return self._values[index]

    def __getitem__(self, index: int) -> Any:
        return self._values[index]

    def __getattr__(self, name: str) -> Any:
        if name in self._names:
            return self._values[self._names[name]]
        raise AttributeError(f"Tuple has no field '{name}'")

    def __len__(self) -> int:
        return len(self._values)
