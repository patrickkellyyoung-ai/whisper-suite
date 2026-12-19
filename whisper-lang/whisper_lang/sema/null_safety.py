"""WHISP-033: Null-safety & Optional (`T?`, `?.`, `??`) checker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


class NullSafetyError(TypeError):
    """Raised when an unchecked dereference is attempted on an Optional `T?`."""


@dataclass
class VarState:
    base_type: str
    is_optional: bool
    narrowed_non_null: bool = False


class NullSafetyChecker:
    """Enforces null-safety on `Option<T>` / `T?` bindings."""

    def __init__(self) -> None:
        self._vars: Dict[str, VarState] = {}

    def declare(self, name: str, type_name: str) -> None:
        is_opt = type_name.endswith("?") or type_name.startswith("Option<")
        base = type_name[:-1] if type_name.endswith("?") else type_name
        self._vars[name] = VarState(base_type=base, is_optional=is_opt)

    def narrow_non_null(self, name: str) -> None:
        if name not in self._vars:
            raise KeyError(f"Unknown variable: {name}")
        self._vars[name].narrowed_non_null = True

    def check_member_access(self, name: str, member: str, optional_chain: bool = False) -> str:
        st = self._vars.get(name)
        if st is None:
            raise KeyError(f"Unknown variable: {name}")
        if st.is_optional and not st.narrowed_non_null and not optional_chain:
            raise NullSafetyError(
                f"Unsafe member access '{name}.{member}' on optional '{st.base_type}?'; use '?.' or null check"
            )
        return f"{st.base_type}.{member}"

    def check_coalesce(self, name: str, fallback_type: str) -> str:
        st = self._vars.get(name)
        if st is None:
            raise KeyError(f"Unknown variable: {name}")
        return fallback_type
