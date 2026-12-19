"""WHISP-397: `py_try(fn, *args)` converting Python exceptions to Whisper `Result`."""

from __future__ import annotations

from typing import Any, Callable, Dict


def py_try(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Dict[str, Any]:
    try:
        return {"ok": True, "value": fn(*args, **kwargs), "error": None}
    except Exception as exc:
        return {"ok": False, "value": None, "error": f"{type(exc).__name__}: {exc}"}
