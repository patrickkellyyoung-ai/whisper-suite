"""Runtime trait tables for Whisper: conformance and method dispatch."""
from __future__ import annotations

import re
from typing import Any, Callable

from whisper_lang.frontend.trait_parser import parse_impl, parse_trait

_FN_NAME = re.compile(r"\bfn\s+([A-Za-z_][A-Za-z0-9_]*)")


def _source(text: str) -> str:
    return text.strip() + "\n"


class TraitError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class TraitRuntime:
    def __init__(self) -> None:
        self.traits: dict[str, dict[str, bool]] = {}
        self.defaults: dict[tuple[str, str], Callable[..., Any]] = {}
        self.impls: dict[tuple[str, str], dict[str, Callable[..., Any]]] = {}

    def load_trait(self, source: str) -> list[str]:
        decl = parse_trait(_source(source))
        if decl.name in self.traits:
            raise TraitError(f"trait {decl.name} is already defined")
        required = {method.name: True for method in decl.methods}
        self.traits[decl.name] = required
        return [method.name for method in decl.methods]

    def set_default(self, trait: str, method: str, fn: Callable[..., Any]) -> None:
        if trait not in self.traits:
            raise TraitError(f"unknown trait {trait}")
        if method not in self.traits[trait]:
            raise TraitError(f"trait {trait} has no method {method}")
        self.traits[trait][method] = False
        self.defaults[(trait, method)] = fn

    def load_impl(self, source: str, methods: dict[str, Callable[..., Any]]) -> None:
        decl = parse_impl(_source(source))
        if decl.trait_name not in self.traits:
            raise TraitError(f"unknown trait {decl.trait_name}")
        provided = []
        for line in decl.methods:
            match = _FN_NAME.search(line)
            if match:
                provided.append(match.group(1))
        unknown = [name for name in provided if name not in self.traits[decl.trait_name]]
        if unknown:
            raise TraitError(f"impl {decl.trait_name} for {decl.type_name} has unknown methods {unknown}")
        missing_bodies = [name for name in provided if name not in methods]
        if missing_bodies:
            raise TraitError(f"impl {decl.trait_name} for {decl.type_name} is missing bodies for {missing_bodies}")
        required = [name for name, is_required in self.traits[decl.trait_name].items() if is_required]
        missing = [name for name in required if name not in provided]
        if missing:
            raise TraitError(
                f"impl {decl.trait_name} for {decl.type_name} is missing required methods {missing}"
            )
        key = (decl.trait_name, decl.type_name)
        if key in self.impls:
            raise TraitError(f"impl {decl.trait_name} for {decl.type_name} is already registered")
        self.impls[key] = dict(methods)

    def call(self, trait: str, type_name: str, method: str, receiver: Any, *args: Any) -> Any:
        if trait not in self.traits or method not in self.traits[trait]:
            raise TraitError(f"{trait}.{method} is not a trait method")
        table = self.impls.get((trait, type_name))
        if table is None:
            raise TraitError(f"no impl {trait} for {type_name}")
        fn = table.get(method) or self.defaults.get((trait, method))
        if fn is None:
            raise TraitError(f"{type_name} has no implementation of {trait}.{method}")
        return fn(receiver, *args)
