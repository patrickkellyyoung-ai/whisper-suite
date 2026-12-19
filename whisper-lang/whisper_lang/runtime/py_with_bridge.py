"""WHISP-403: Python context manager (`with py_obj:`) bridge in Whisper.

Gives Whisper code one uniform, checked way to drive Python context
managers: ``WhisperWith`` is the runtime object a lowered
``with py_obj:`` block talks to — ``enter()`` returns the ``__enter__``
result and ``exit(exc)`` returns whether the exception is suppressed —
backed by a strict state machine (double-enter and double-exit are
typed errors, entering a non-context-manager is refused up front).
``open_context`` accepts an instance or a zero-arg factory,
``managed(*cms)`` enters several resources and unwinds them in reverse
(including partial-entry failure), ``suppress(*exc_types)`` mirrors
``contextlib.suppress``, and ``AsyncWhisperWith`` covers
``__aenter__``/``__aexit__`` objects.
"""
from __future__ import annotations

import contextlib
import inspect


class WithBridgeError(TypeError):
    pass


def _is_cm(obj) -> bool:
    return hasattr(obj, "__enter__") and hasattr(obj, "__exit__")


def _resolve_cm(cm_or_factory):
    obj = cm_or_factory() if callable(cm_or_factory) and not _is_cm(cm_or_factory) \
        else cm_or_factory
    if not _is_cm(obj):
        raise WithBridgeError(
            f"{type(obj).__name__!r} object is not a context manager "
            f"(needs __enter__ and __exit__)")
    return obj


class WhisperWith:
    """State-machine wrapper a lowered Whisper `with` block drives."""

    def __init__(self, cm_or_factory):
        self._cm = _resolve_cm(cm_or_factory)
        self._state = "new"  # new -> entered -> exited

    @property
    def state(self) -> str:
        return self._state

    @property
    def context_manager(self):
        return self._cm

    def enter(self):
        if self._state != "new":
            raise WithBridgeError(
                f"cannot enter context manager in state {self._state!r}")
        self._state = "entered"
        try:
            return self._cm.__enter__()
        except BaseException:
            self._state = "exited"
            raise

    def exit(self, exc: BaseException | None = None) -> bool:
        """Exit with an optional in-flight exception; True = suppressed."""
        if self._state != "entered":
            raise WithBridgeError(
                f"cannot exit context manager in state {self._state!r}")
        self._state = "exited"
        if exc is None:
            result = self._cm.__exit__(None, None, None)
        else:
            result = self._cm.__exit__(type(exc), exc, exc.__traceback__)
        return bool(result)

    def __enter__(self):
        return self.enter()

    def __exit__(self, exc_type, exc, tb):
        return self.exit(exc)


def open_context(cm_or_factory) -> WhisperWith:
    return WhisperWith(cm_or_factory)


class AsyncWhisperWith:
    """Async variant for __aenter__/__aexit__ context managers."""

    def __init__(self, cm_or_factory):
        obj = cm_or_factory() if callable(cm_or_factory) \
            and not hasattr(cm_or_factory, "__aenter__") else cm_or_factory
        if not (hasattr(obj, "__aenter__") and hasattr(obj, "__aexit__")):
            raise WithBridgeError(
                f"{type(obj).__name__!r} object is not an async context manager "
                f"(needs __aenter__ and __aexit__)")
        self._cm = obj
        self._state = "new"

    @property
    def state(self) -> str:
        return self._state

    async def enter(self):
        if self._state != "new":
            raise WithBridgeError(
                f"cannot enter async context manager in state {self._state!r}")
        self._state = "entered"
        try:
            return await self._cm.__aenter__()
        except BaseException:
            self._state = "exited"
            raise

    async def exit(self, exc: BaseException | None = None) -> bool:
        if self._state != "entered":
            raise WithBridgeError(
                f"cannot exit async context manager in state {self._state!r}")
        self._state = "exited"
        if exc is None:
            result = await self._cm.__aexit__(None, None, None)
        else:
            result = await self._cm.__aexit__(type(exc), exc, exc.__traceback__)
        return bool(result)

    async def __aenter__(self):
        return await self.enter()

    async def __aexit__(self, exc_type, exc, tb):
        return await self.exit(exc)


@contextlib.contextmanager
def managed(*cms):
    """Enter several context managers; exit in reverse order.

    Yields the list of ``__enter__`` results. If entering one fails,
    already-entered managers are exited (in reverse) before the error
    propagates. Exceptions in the body exit all managers with that
    exception, innermost suppressing last-wins semantics of the stack.
    """
    stack = contextlib.ExitStack()
    entered = []
    try:
        for cm in cms:
            entered.append(stack.enter_context(_resolve_cm(cm)))
        yield entered
    finally:
        stack.close()


@contextlib.contextmanager
def suppress(*exc_types):
    """Suppress exactly the listed exception types (Whisper `with` helper)."""
    if not exc_types or not all(isinstance(t, type) and
                                issubclass(t, BaseException) for t in exc_types):
        raise WithBridgeError(
            f"suppress expects exception types, got {exc_types!r}")
    try:
        yield
    except exc_types:
        return


def run_with(cm_or_factory, body):
    """Run ``body(entered)`` inside the context; returns body's result.

    The Whisper-shaped convenience: exceptions from ``body`` are passed
    to ``__exit__`` and re-raised unless the manager suppresses them.
    """
    with WhisperWith(cm_or_factory) as entered:
        return body(entered)
