"""Lexical file/socket ownership and LIFO defer cleanup across Result propagation."""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Protocol, TypeVar

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.values import Result


class ResourceError(Exception):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


class ResultPropagation(Exception):
    """The exact guest Error Result crossing a function's resource scopes."""

    code = "RESULT_ERROR"

    def __init__(self, result: Result):
        self.result = result
        super().__init__(f"guest Result error: {result.value!r}")


def propagate_result(result: Result) -> object:
    if not isinstance(result, Result) or not isinstance(result.ok, bool):
        raise ResourceError("INVALID_INPUT", "expected shared runtime Result")
    if not result.ok:
        raise ResultPropagation(result)
    return result.value


class Closable(Protocol):
    def close(self) -> None: ...


T = TypeVar("T", bound=Closable)


class ResourceScope:
    """Own closeable handles and defer callbacks in one lexical execution scope.

    Ownership of a handle is transferred here, not duplicated between scopes.
    Re-registering the same handle in this scope is idempotent. Cleanup runs
    once, in reverse registration order; failures propagate after all callbacks
    have been attempted by ExitStack. Result errors are never suppressed.
    """

    def __init__(self):
        self._stack = ExitStack()
        self._owned: dict[int, Closable] = {}
        self._active = self._closed = False

    def __enter__(self) -> ResourceScope:
        if self._active or self._closed:
            raise ResourceError("SCOPE_STATE", "resource scope cannot be reentered")
        self._active = True
        return self

    def _require_active(self) -> None:
        if not self._active:
            raise ResourceError("SCOPE_STATE", "resource registration requires an active scope")

    def own(self, resource: T) -> T:
        self._require_active()
        close = getattr(resource, "close", None)
        if not callable(close):
            raise ResourceError("INVALID_INPUT", "owned resource must provide close()")
        if id(resource) not in self._owned:
            self._stack.callback(close)
            self._owned[id(resource)] = resource
        return resource

    def defer(self, callback: Callable[..., object], *args, **kwargs) -> None:
        self._require_active()
        if not callable(callback):
            raise ResourceError("INVALID_INPUT", "defer requires a callable")
        self._stack.callback(callback, *args, **kwargs)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self._closed:
            return False
        self._require_active()
        self._active = False
        self._closed = True
        try:
            return self._stack.__exit__(exc_type, exc_value, traceback)
        finally:
            self._owned.clear()

    def close(self) -> None:
        self.__exit__(None, None, None)


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_whisp_080_resources.py"), "-q"])
    if result == 0:
        print("WHISP_080_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
