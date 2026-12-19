"""Central registry for Whisper's Python reference standard library.

The registry is shared by the interpreter and source module resolver. Imports are
explicitly allow-listed; importing a Whisper module never falls through to Python.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    # Running this deliverable directly puts stdlib/ ahead of Python's stdlib;
    # remove it before imports so our sibling collections.py cannot shadow it.
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import importlib
import re
from pathlib import Path
from types import ModuleType
from typing import Any

_MODULES = {
    "assert": "assert_lib", "assert_lib": "assert_lib", "atlas": "atlas_client",
    "atlas_client": "atlas_client", "collections": "collections", "crypto": "crypto_lib",
    "crypto_lib": "crypto_lib", "data_formats": "data_formats", "fs": "fs",
    "http": "http_lib", "http_lib": "http_lib", "io": ".v2_ai.std_mmap", "json": "json_lib",
    "json_lib": "json_lib", "math": "math_lib", "math_lib": "math_lib",
    "os": "os_lib", "os_lib": "os_lib", "strings": "strings", "time": "time_lib",
    "time_lib": "time_lib", "text_ai": "text_ai", "text": "text_lib", "text_lib": "text_lib",
    "stats": "stats_lib", "stats_lib": "stats_lib",
    "parallel": "parallel_lib", "quant": ".v2_ai.quant_types",
    "trie": "trie_lib",
    "shell": "shell_lib", "shell_lib": "shell_lib",
}
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class StdlibRegistry:
    """Resolve module aliases and expose only declared public exports."""

    def __init__(self) -> None:
        self._loaded: dict[str, ModuleType] = {}

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(sorted(_MODULES))

    def is_stdlib_module(self, name: str) -> bool:
        return name in _MODULES

    def load_module(self, name: str) -> ModuleType:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ImportError(f"invalid Whisper stdlib module name: {name!r}")
        key = name.lower()
        if key not in _MODULES:
            raise ImportError(f"unknown Whisper stdlib module: {name}")
        if key not in self._loaded:
            self._loaded[key] = importlib.import_module(f".{_MODULES[key]}", "whisper_lang.stdlib")
        return self._loaded[key]

    def exports(self, name: str) -> dict[str, Any]:
        module = self.load_module(name)
        explicit = getattr(module, "EXPORTS", None)
        if isinstance(explicit, dict):
            return dict(explicit)
        names = getattr(module, "__all__", ())
        if names:
            return {item: getattr(module, item) for item in names
                    if isinstance(item, str) and not item.startswith("_") and hasattr(module, item)}
        # Legacy modules predate __all__; only export objects defined by that
        # module, never imported implementation details such as os or typing.
        return {name: value for name, value in vars(module).items()
                if not name.startswith("_") and callable(value)
                and getattr(value, "__module__", None) == module.__name__}

    def import_into(self, name: str, namespace: dict[str, Any], alias: str | None = None) -> ModuleType:
        module = self.load_module(name)
        namespace[alias or name.split(".")[-1]] = module
        return module

    def import_names(self, name: str, names: list[str], namespace: dict[str, Any]) -> None:
        available = self.exports(name)
        for item in names:
            if item not in available:
                raise ImportError(f"{item!r} is not exported by Whisper stdlib module {name!r}")
        namespace.update({item: available[item] for item in names})


DEFAULT_STDLIB = StdlibRegistry()


def main() -> int:
    registry = StdlibRegistry()
    assert len(registry.module_names) >= 10
    assert registry.exports("math")["sqrt"](81) == 9
    print("WHISP-098 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
