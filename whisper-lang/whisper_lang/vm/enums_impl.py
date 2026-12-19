"""Algebraic enum payloads & impl method dispatch for Whisper (.wh) v0.2."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class EnumValue:
    """Runtime instance of a tagged algebraic enum variant."""

    enum_name: str
    variant: str
    payload: tuple[Any, ...] = ()


class EnumDef:
    """Definition of an algebraic enum with named variants."""

    def __init__(self, name: str, variants: dict[str, int]) -> None:
        self.name = name
        self.variants = dict(variants)

    def construct(self, variant: str, *payload: Any) -> EnumValue:
        if variant not in self.variants:
            raise ValueError(f"Unknown variant {variant!r} for enum {self.name}")
        expected = self.variants[variant]
        if len(payload) != expected:
            raise TypeError(f"{self.name}.{variant} expects {expected} args, got {len(payload)}")
        return EnumValue(enum_name=self.name, variant=variant, payload=payload)


class ImplRegistry:
    """Registry for `impl Type:` method blocks and dynamic method dispatch."""

    def __init__(self) -> None:
        self._methods: dict[str, dict[str, Callable[..., Any]]] = {}

    def register_impl(self, type_name: str, method_name: str, fn: Callable[..., Any]) -> None:
        self._methods.setdefault(type_name, {})[method_name] = fn

    def dispatch(self, obj: Any, method_name: str, *args: Any, **kwargs: Any) -> Any:
        type_name = obj.enum_name if isinstance(obj, EnumValue) else type(obj).__name__
        methods = self._methods.get(type_name, {})
        if method_name not in methods:
            raise AttributeError(f"Type {type_name!r} has no method {method_name!r}")
        return methods[method_name](obj, *args, **kwargs)


def main() -> int:
    shape_enum = EnumDef("Shape", {"Circle": 1, "Rect": 2})
    c = shape_enum.construct("Circle", 3.0)
    r = shape_enum.construct("Rect", 4.0, 5.0)

    reg = ImplRegistry()
    reg.register_impl(
        "Shape",
        "area",
        lambda self: (3.14159 * self.payload[0] ** 2)
        if self.variant == "Circle"
        else (self.payload[0] * self.payload[1]),
    )
    assert abs(reg.dispatch(c, "area") - 28.27431) < 1e-4
    assert reg.dispatch(r, "area") == 20.0
    print("WHISP_209_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
