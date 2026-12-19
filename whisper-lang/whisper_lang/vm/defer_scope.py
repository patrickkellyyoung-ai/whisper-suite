"""Context-managed resource scopes (with / defer) for Whisper Lang (WHISP-217).

Provides deterministic LIFO ``defer`` callbacks and ``with`` resource scope
management that guarantees cleanup even when exceptions occur.
"""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any, Callable, List


class DeferScope:
    """Deterministic LIFO defer stack."""

    def __init__(self) -> None:
        self._callbacks: List[Callable[[], Any]] = []

    def defer(self, fn: Callable[[], Any]) -> None:
        """Register a cleanup callback to run in LIFO order on scope exit."""
        if not callable(fn):
            raise TypeError("defer() requires a callable")
        self._callbacks.append(fn)

    def __enter__(self) -> "DeferScope":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        first_err: BaseException | None = None
        while self._callbacks:
            cb = self._callbacks.pop()
            try:
                cb()
            except BaseException as err:
                if first_err is None:
                    first_err = err
        if exc is None and first_err is not None:
            raise first_err
        return False


class ResourceScope:
    """Combined ``with`` + ``defer`` resource scope using ExitStack."""

    def __init__(self) -> None:
        self._stack = ExitStack()

    def enter(self, cm: Any) -> Any:
        """Enter a context-managed resource and register its exit."""
        return self._stack.enter_context(cm)

    def defer(self, fn: Callable[[], Any]) -> None:
        """Register a deferred cleanup callback in LIFO order."""
        if not callable(fn):
            raise TypeError("defer() requires a callable")
        self._stack.callback(fn)

    def __enter__(self) -> "ResourceScope":
        self._stack.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return bool(self._stack.__exit__(exc_type, exc, tb))


def main() -> int:
    events: List[str] = []

    # 1. Normal LIFO order
    with DeferScope() as scope:
        scope.defer(lambda: events.append("first"))
        scope.defer(lambda: events.append("second"))
        scope.defer(lambda: events.append("third"))
    assert events == ["third", "second", "first"], f"Bad LIFO order: {events}"

    # 2. Exception-safe cleanup
    events.clear()
    caught = False
    try:
        with ResourceScope() as rscope:
            rscope.defer(lambda: events.append("cleanup-1"))
            rscope.defer(lambda: events.append("cleanup-2"))
            raise ValueError("boom")
    except ValueError:
        caught = True
    assert caught
    assert events == ["cleanup-2", "cleanup-1"]

    print("WHISP-217_DEFER_SCOPE_PASS: LIFO defer and exception-safe ResourceScope verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
