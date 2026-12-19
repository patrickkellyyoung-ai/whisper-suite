"""WHISP-215: Operator overloading via standard traits (`Add`, `Sub`, `Eq`, `Display`)."""
from __future__ import annotations

from typing import Any, Callable


class TraitRegistry:
    """Registry mapping user struct types to trait implementations (`Add`, `Sub`, `Eq`, `Display`)."""

    def __init__(self) -> None:
        self._impls: dict[tuple[type, str], dict[str, Callable[..., Any]]] = {}

    def register(self, cls: type, trait: str, methods: dict[str, Callable[..., Any]]) -> None:
        if trait not in ("Add", "Sub", "Eq", "Display"):
            raise ValueError(f"unsupported trait: {trait!r}")
        self._impls[(cls, trait)] = dict(methods)

    def has_trait(self, obj: Any, trait: str) -> bool:
        return (type(obj), trait) in self._impls

    def add(self, lhs: Any, rhs: Any) -> Any:
        impl = self._impls.get((type(lhs), "Add"))
        if impl and "add" in impl:
            return impl["add"](lhs, rhs)
        return lhs + rhs

    def sub(self, lhs: Any, rhs: Any) -> Any:
        impl = self._impls.get((type(lhs), "Sub"))
        if impl and "sub" in impl:
            return impl["sub"](lhs, rhs)
        return lhs - rhs

    def eq(self, lhs: Any, rhs: Any) -> bool:
        impl = self._impls.get((type(lhs), "Eq"))
        if impl and "eq" in impl:
            return bool(impl["eq"](lhs, rhs))
        return bool(lhs == rhs)

    def display(self, obj: Any) -> str:
        impl = self._impls.get((type(obj), "Display"))
        if impl and "fmt" in impl:
            return str(impl["fmt"](obj))
        return str(obj)
