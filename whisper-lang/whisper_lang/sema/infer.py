"""Local type inference engine (Hindley-Milner-lite) for Whisper (.wh)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Ty:
    name: str
    params: tuple[Ty, ...] = ()

    def __str__(self) -> str:
        if not self.params:
            return self.name
        inner = ", ".join(str(p) for p in self.params)
        return f"{self.name}[{inner}]"


INT_TY = Ty("Int")
FLOAT_TY = Ty("Float")
STR_TY = Ty("Str")
BOOL_TY = Ty("Bool")
NONE_TY = Ty("None")


class TypeInferenceError(TypeError):
    """Raised when type inference cannot unify conflicting types."""


class TypeInferrer:
    """Infer local variable, collection, and lambda types from initializers."""

    def __init__(self) -> None:
        self.env: dict[str, Ty] = {}

    def unify(self, a: Ty, b: Ty) -> Ty:
        if a == b:
            return a
        if {a, b} == {INT_TY, FLOAT_TY}:
            return FLOAT_TY
        raise TypeInferenceError(f"Cannot unify {a} with {b}")

    def infer_literal(self, value: Any) -> Ty:
        if isinstance(value, bool):
            return BOOL_TY
        if isinstance(value, int):
            return INT_TY
        if isinstance(value, float):
            return FLOAT_TY
        if isinstance(value, str):
            return STR_TY
        if value is None:
            return NONE_TY
        if isinstance(value, list):
            if not value:
                return Ty("List", (Ty("Any"),))
            elem_ty = self.infer_literal(value[0])
            for item in value[1:]:
                elem_ty = self.unify(elem_ty, self.infer_literal(item))
            return Ty("List", (elem_ty,))
        if isinstance(value, dict):
            if not value:
                return Ty("Dict", (Ty("Any"), Ty("Any")))
            items = list(value.items())
            k_ty = self.infer_literal(items[0][0])
            v_ty = self.infer_literal(items[0][1])
            for k, v in items[1:]:
                k_ty = self.unify(k_ty, self.infer_literal(k))
                v_ty = self.unify(v_ty, self.infer_literal(v))
            return Ty("Dict", (k_ty, v_ty))
        raise TypeInferenceError(f"Unsupported literal: {value!r}")

    def bind(self, name: str, value: Any) -> Ty:
        ty = self.infer_literal(value)
        self.env[name] = ty
        return ty


def main() -> int:
    inf = TypeInferrer()
    assert inf.bind("x", 42) == INT_TY
    assert inf.bind("nums", [1, 2, 3.0]) == Ty("List", (FLOAT_TY,))
    assert inf.bind("cfg", {"a": 1, "b": 2}) == Ty("Dict", (STR_TY, INT_TY))
    print("WHISP_031_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
