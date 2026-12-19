"""WHISP-036: Trait definition & implementation checker."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


class TraitError(TypeError):
    """Raised when an impl block is missing a trait method or has a signature mismatch."""


@dataclass(frozen=True)
class MethodSig:
    name: str
    params: Tuple[str, ...]
    return_type: str


class TraitChecker:
    """Validates that `impl Trait for Type` implements all required methods with matching signatures."""

    def __init__(self) -> None:
        self._traits: Dict[str, Dict[str, MethodSig]] = {}

    def define_trait(self, trait_name: str, methods: List[MethodSig]) -> None:
        self._traits[trait_name] = {m.name: m for m in methods}

    def check_impl(self, trait_name: str, type_name: str, impl_methods: List[MethodSig]) -> None:
        required = self._traits.get(trait_name)
        if required is None:
            raise KeyError(f"Unknown trait: {trait_name}")
        provided = {m.name: m for m in impl_methods}

        for m_name, req_sig in required.items():
            if m_name not in provided:
                raise TraitError(
                    f"Type '{type_name}' missing required method '{m_name}' for trait '{trait_name}'"
                )
            got = provided[m_name]
            if got.params != req_sig.params or got.return_type != req_sig.return_type:
                raise TraitError(
                    f"Signature mismatch for '{type_name}.{m_name}' in trait '{trait_name}': "
                    f"expected {req_sig.params} -> {req_sig.return_type}, got {got.params} -> {got.return_type}"
                )
