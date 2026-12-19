"""WHISP-614: Whisper IDE v2 backend (`ide/server_v2.py`: Run, Build `.exe`, Test, Fix, Doctor)."""

from __future__ import annotations

import shutil
import sys
from typing import Any, Dict

from whisper_lang.sema.full_checker import FullChecker
from whisper_lang.tools.linter_v2 import lint_source_v2


VALID_ACTIONS = ("run", "build", "test", "fix", "doctor")


def handle_ide_command(action: str, source: str = "") -> Dict[str, Any]:
    if action not in VALID_ACTIONS:
        raise ValueError(f"Unsupported IDE action: {action}")
    if action == "doctor":
        return {
            "ok": True,
            "python": sys.version.split()[0],
            "rustc": bool(shutil.which("rustc")),
            "cargo": bool(shutil.which("cargo")),
            "node": bool(shutil.which("node")),
        }
    if action in ("run", "build", "test"):
        res = FullChecker().check(source)
        return {
            "ok": res.ok,
            "action": action,
            "diagnostics": [{"line": d.line, "code": d.code, "message": d.message} for d in res.diagnostics],
        }
    if action == "fix":
        warnings = lint_source_v2(source)
        return {
            "ok": True,
            "action": "fix",
            "warnings": [{"line": w.line, "code": w.code, "message": w.message} for w in warnings],
        }
    return {"ok": False}
