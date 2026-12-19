"""WHISP-029: Public/private visibility enforcement across module boundaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


class VisibilityError(PermissionError):
    """Raised when a private symbol is accessed from another module."""


@dataclass(frozen=True)
class Symbol:
    module: str
    name: str
    is_public: bool = False


class VisibilityChecker:
    """Enforces `pub` vs private symbol access across Whisper module boundaries."""

    def __init__(self) -> None:
        self._symbols: Dict[Tuple[str, str], Symbol] = {}

    def register(self, module: str, name: str, is_public: bool = False) -> Symbol:
        sym = Symbol(module=module, name=name, is_public=is_public)
        self._symbols[(module, name)] = sym
        return sym

    def check_access(self, caller_module: str, target_module: str, name: str) -> Symbol:
        sym = self._symbols.get((target_module, name))
        if sym is None:
            raise KeyError(f"Symbol {target_module}.{name} not found")
        if caller_module != target_module and not sym.is_public:
            raise VisibilityError(
                f"Cannot access private symbol '{name}' of module '{target_module}' from '{caller_module}'"
            )
        return sym
