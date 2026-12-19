"""WHISP-076: Day-1 seamless Python interop (`pyimport` bridge)."""

from __future__ import annotations

import importlib
from typing import Any, Dict

# Interpreter/parser imports are deferred to execute_wh_with_pyimport()
# (WHISP-423): importing the bridge alone must stay cheap (<25ms cold
# overhead) so scripts pay for the VM only when they actually run .wh code.


class PyImportBridge:
    """Loads Python modules for Whisper `pyimport` statements with automatic value marshaling."""

    def __init__(self) -> None:
        self.modules: Dict[str, Any] = {}

    def pyimport(self, module_name: str, alias: str | None = None) -> Any:
        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # WHISP-408: actionable diagnostic (`Run: whisper pkg py-add ...`),
            # still a ModuleNotFoundError for existing handlers.
            from whisper_lang.runtime.py_missing_diag import MissingPackageError
            raise MissingPackageError(module_name, context="pyimport", exc=exc) from exc
        key = alias or module_name.split(".")[-1]
        self.modules[key] = mod
        return mod


def execute_wh_with_pyimport(source: str, entry: str = "main") -> Any:
    """Execute a `.wh` program containing `pyimport <mod>` lines."""
    from whisper_lang.vm.interpreter import WhisperInterpreter
    from whisper_lang.frontend.parser import parse_program

    bridge = PyImportBridge()
    wh_lines = []
    for line in source.splitlines():
        s = line.strip()
        if s.startswith("pyimport "):
            rest = s[len("pyimport "):].strip()
            if " as " in rest:
                mod_name, alias = [x.strip() for x in rest.split(" as ", 1)]
                bridge.pyimport(mod_name, alias)
            else:
                bridge.pyimport(rest)
        else:
            wh_lines.append(line)

    mod = parse_program("\n".join(wh_lines))
    interp = WhisperInterpreter(mod)
    interp.globals.update(bridge.modules)
    return interp.call(entry, [])
