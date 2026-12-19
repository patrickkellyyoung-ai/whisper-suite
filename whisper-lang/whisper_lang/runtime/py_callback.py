"""WHISP-411: Python callback -> Whisper closure marshaling.

``as_python_callback`` wraps a Whisper-side closure (any callable, or
an object exposing ``.call(*args)``) so ordinary Python code can call
it: arguments are marshalled Python -> Whisper values and the result
back Whisper -> Python, using the v1 marshal conversions plus native
VM-value unboxing. The adapter pre-checks arity against the wrapped
callable's signature when known, tracks call count/last signature,
and wraps failures in ``CallbackError`` with the original exception
chained. ``as_whisper_callable`` is the inverse direction (built on
v1's ``PythonCallable``), and ``CallbackRegistry`` lets pyimported
modules fetch named Whisper closures by name.
"""
from __future__ import annotations

import inspect

from whisper_lang.runtime.py_marshal import MarshalError
from whisper_lang.runtime.py_marshal import PythonCallable
from whisper_lang.runtime.py_marshal import to_python as _marshal_to_python
from whisper_lang.runtime.py_marshal import to_whisper as _marshal_to_whisper
from whisper_lang.vm.values import Bool, Float, Int, List as VMList, Str, Struct


class CallbackError(TypeError):
    pass


def _to_native(value):
    """VM value / v1 wrapper -> plain Python value (recursive)."""
    if isinstance(value, Int):
        return value.n
    if isinstance(value, Float):
        return value.n
    if isinstance(value, Bool):
        return value.n
    if isinstance(value, Str):
        return value.text
    if isinstance(value, VMList):
        return [_to_native(v) for v in value.items]
    if isinstance(value, Struct):
        return {k: _to_native(v) for k, v in value.fields}
    try:
        return _marshal_to_python(value, structs_as="dict")
    except MarshalError:
        return value


def _unwrap_callable(obj):
    """Return (callable, display_name) for a closure-like object."""
    if callable(obj):
        return obj, getattr(obj, "__name__", type(obj).__name__)
    call = getattr(obj, "call", None)
    if callable(call):
        return call, type(obj).__name__ + ".call"
    raise CallbackError(
        f"object of type {type(obj).__name__} is not callable and has no .call()")


class WhisperClosureAdapter:
    """Python-callable facade over a Whisper closure."""

    def __init__(self, whisper_fn, *, name: str | None = None):
        self._fn, detected = _unwrap_callable(whisper_fn)
        self.name = name or detected
        self.call_count = 0
        self.last_signature = None
        try:
            self._signature = inspect.signature(self._fn)
        except (TypeError, ValueError):
            self._signature = None

    def signature(self) -> str:
        return str(self._signature) if self._signature is not None else "(...)"

    def _check_arity(self, args, kwargs):
        if self._signature is None:
            return
        try:
            self._signature.bind(*args, **kwargs)
        except TypeError as exc:
            raise CallbackError(
                f"{self.name}: argument mismatch for {self.signature()}: {exc}") from exc

    def __call__(self, *args, **kwargs):
        self._check_arity(args, kwargs)
        w_args = tuple(_marshal_to_whisper(a) for a in args)
        w_kwargs = {k: _marshal_to_whisper(v) for k, v in kwargs.items()}
        self.call_count += 1
        self.last_signature = (args, kwargs)
        try:
            result = self._fn(*w_args, **w_kwargs)
        except CallbackError:
            raise
        except Exception as exc:
            raise CallbackError(
                f"{self.name} raised {type(exc).__name__}: {exc}") from exc
        return _to_native(result)

    def __repr__(self):
        return f"WhisperClosureAdapter({self.name}, calls={self.call_count})"


def as_python_callback(whisper_fn, *, name: str | None = None) -> WhisperClosureAdapter:
    return WhisperClosureAdapter(whisper_fn, name=name)


def as_whisper_callable(py_fn) -> PythonCallable:
    """Inverse direction: a Python function callable from Whisper code
    (v1 ``PythonCallable``: marshals in and out)."""
    if not callable(py_fn):
        raise CallbackError(f"expected a callable, got {type(py_fn).__name__}")
    return PythonCallable(py_fn)


class CallbackRegistry:
    """Named Whisper closures other code (pyimported modules) can fetch."""

    def __init__(self):
        self._callbacks: dict[str, WhisperClosureAdapter] = {}

    def register(self, name: str, whisper_fn) -> WhisperClosureAdapter:
        if not isinstance(name, str) or not name:
            raise CallbackError(f"registry name must be a non-empty string, got {name!r}")
        adapter = as_python_callback(whisper_fn, name=name)
        self._callbacks[name] = adapter
        return adapter

    def get(self, name: str) -> WhisperClosureAdapter:
        try:
            return self._callbacks[name]
        except KeyError:
            raise CallbackError(
                f"no Whisper closure registered under {name!r}; "
                f"registered: {sorted(self._callbacks)}") from None

    def unregister(self, name: str) -> bool:
        return self._callbacks.pop(name, None) is not None

    def names(self) -> list[str]:
        return sorted(self._callbacks)

    def clear(self) -> None:
        self._callbacks.clear()

    def __contains__(self, name):
        return name in self._callbacks


def adapt_callbacks(mapping: dict) -> dict:
    """Wrap every value of a {name: whisper_fn} mapping as a callback."""
    return {name: as_python_callback(fn, name=name) for name, fn in mapping.items()}


__all__ = [
    "CallbackError", "WhisperClosureAdapter", "as_python_callback",
    "as_whisper_callable", "CallbackRegistry", "adapt_callbacks",
]
