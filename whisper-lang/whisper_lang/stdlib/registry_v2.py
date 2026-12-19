"""WHISP-338: Unified Stdlib Registry v2 wiring all stdlib modules into `whisper run`."""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Dict, List

_STDLIB_DIR = Path(__file__).resolve().parent
_BUILTIN_ALIASES = {
    "io": "whisper_lang.v2_ai.std_mmap",
    "quant": "whisper_lang.v2_ai.quant_types",
}


class StdlibRegistryV2:
    """Discovers and resolves `std.<name>` and `<name>` stdlib modules."""

    def __init__(self, stdlib_dir: Path | None = None) -> None:
        self.stdlib_dir = stdlib_dir or _STDLIB_DIR
        self._modules: Dict[str, str] = {}
        self._cache: Dict[str, ModuleType] = {}
        self.discover()

    def discover(self) -> List[str]:
        self._modules.clear()
        for path in sorted(self.stdlib_dir.glob("*.py")):
            if path.name.startswith("_"):
                continue
            mod_name = path.stem
            fq_name = f"whisper_lang.stdlib.{mod_name}"
            self._modules[mod_name] = fq_name
            self._modules[f"std.{mod_name}"] = fq_name
        if self.stdlib_dir == _STDLIB_DIR:
            for name, fq_name in _BUILTIN_ALIASES.items():
                self._modules[name] = self._modules[f"std.{name}"] = fq_name
        return sorted({k for k in self._modules if not k.startswith("std.")})

    def list_modules(self) -> List[str]:
        return sorted({k for k in self._modules if not k.startswith("std.")})

    def resolve(self, name: str) -> ModuleType:
        fq_name = self._modules.get(name)
        if fq_name is None:
            raise ImportError(f"Unknown Whisper stdlib module: {name}")
        if fq_name not in self._cache:
            self._cache[fq_name] = importlib.import_module(fq_name)
        return self._cache[fq_name]
