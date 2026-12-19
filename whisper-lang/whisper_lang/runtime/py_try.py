"""WHISP-420: `py_try` — Result-returning Python calls for Whisper.

``try_call(fn, *args, **kwargs)`` invokes a Python callable and
returns ``WOk(value)`` on success or ``WErr(PyErrorInfo)`` for any
caught exception — Python-side failures become values Whisper code
can branch on, never surprise tracebacks. ``try_import`` does the
same for imports (missing packages carry the WHISP-408 remedy;
policy-blocked imports surface the WHISP-414 decision), and
``try_with`` extends the pattern to context managers. ``BaseException``
siblings (``KeyboardInterrupt``, ``SystemExit``) are *not* caught
unless explicitly listed in ``catch=``.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass, field

from whisper_lang.runtime.py_marshal import WErr, WOk


@dataclass(frozen=True)
class PyErrorInfo:
    type_name: str
    message: str
    remedy: str | None = None
    exc: BaseException | None = field(default=None, repr=False, compare=False)


def _info(exc: BaseException) -> PyErrorInfo:
    remedy = getattr(exc, "command", None)
    if remedy is None and hasattr(exc, "diagnostic"):
        remedy = str(exc.diagnostic).rsplit("Run: ", 1)[-1].strip() or None
    return PyErrorInfo(type(exc).__name__, str(exc), remedy=remedy, exc=exc)


def try_call(fn, *args, catch=(Exception,), **kwargs):
    """Call ``fn(*args, **kwargs)`` -> ``WOk(value)`` | ``WErr(PyErrorInfo)``."""
    if not callable(fn):
        info = PyErrorInfo(
            "TypeError", f"{type(fn).__name__!r} object is not callable")
        return WErr(info)
    try:
        return WOk(fn(*args, **kwargs))
    except catch as exc:  # noqa: BLE001 - by design, becomes a value
        return WErr(_info(exc))


def try_import(module_name: str, *, policy=None):
    """Import under an optional WHISP-414 policy -> WOk(module) | WErr(info)."""
    try:
        if policy is not None:
            policy.enforce(module_name)
        return WOk(importlib.import_module(module_name))
    except ModuleNotFoundError as exc:
        # WHISP-408: surface the actionable diagnostic as the error value.
        from whisper_lang.runtime.py_missing_diag import MissingPackageError
        return WErr(_info(MissingPackageError(module_name, context="pyimport", exc=exc)))
    except Exception as exc:  # noqa: BLE001 - becomes a value
        return WErr(_info(exc))


def try_with(cm_or_factory, body, *, catch=(Exception,)):
    """Enter a context manager, run ``body(entered)``, exit cleanly.

    Enter failures and body failures become ``WErr`` (unless the
    manager suppresses the body exception, which yields ``WOk(None)``);
    exit failures become ``WErr`` too.
    """
    from whisper_lang.runtime.py_with_bridge import WhisperWith
    try:
        ctx = WhisperWith(cm_or_factory)
    except Exception as exc:  # noqa: BLE001
        return WErr(_info(exc))
    try:
        entered = ctx.enter()
    except catch as exc:
        return WErr(_info(exc))
    try:
        result = body(entered)
    except catch as exc:
        try:
            suppressed = ctx.exit(exc)
        except Exception as exit_exc:  # noqa: BLE001
            return WErr(_info(exit_exc))
        return WOk(None) if suppressed else WErr(_info(exc))
    try:
        ctx.exit()
    except Exception as exc:  # noqa: BLE001
        return WErr(_info(exc))
    return WOk(result)


def expect(result):
    """Unwrap a py_try result or raise RuntimeError chained from the cause."""
    if isinstance(result, WOk):
        return result.value
    if isinstance(result, WErr) and isinstance(result.error, PyErrorInfo):
        info = result.error
        raise RuntimeError(f"{info.type_name}: {info.message}") from info.exc
    raise TypeError(f"expect() got {type(result).__name__}, expected WOk/WErr")


def unwrap_or(result, default):
    return result.value if isinstance(result, WOk) else default


__all__ = [
    "PyErrorInfo", "try_call", "try_import", "try_with", "expect",
    "unwrap_or",
]
