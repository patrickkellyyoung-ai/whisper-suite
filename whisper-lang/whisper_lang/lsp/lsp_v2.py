"""WHISP-608: LSP v2 live diagnostics, hover docs & stdlib completion."""

from __future__ import annotations

from typing import Any, Dict, List

from whisper_lang.sema.full_checker import FullChecker
from whisper_lang.stdlib.registry_v2 import StdlibRegistryV2


class WhisperLspV2:
    """Provides live diagnostics, hover docs, and stdlib completion."""

    def __init__(self) -> None:
        self.checker = FullChecker()
        self.registry = StdlibRegistryV2()

    def diagnostics(self, source: str) -> List[Dict[str, Any]]:
        res = self.checker.check(source)
        return [
            {
                "line": d.line - 1,
                "code": d.code,
                "message": d.message,
                "severity": 1,
            }
            for d in res.diagnostics
        ]

    def complete_stdlib(self, prefix: str = "") -> List[Dict[str, str]]:
        mods = self.registry.list_modules()
        return [
            {"label": f"std.{m}", "kind": "module"}
            for m in mods
            if not prefix or m.startswith(prefix) or f"std.{m}".startswith(prefix)
        ]

    def hover(self, symbol: str) -> str | None:
        if symbol.startswith("std."):
            mod_name = symbol[4:]
            if mod_name in self.registry.list_modules():
                mod = self.registry.resolve(symbol)
                return (mod.__doc__ or f"Whisper stdlib module `std.{mod_name}`").strip()
        return None
