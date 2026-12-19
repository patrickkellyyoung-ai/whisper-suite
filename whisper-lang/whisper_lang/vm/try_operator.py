"""The postfix error-propagation operator ``expr?`` for Result and Option (WHISP-206).

Inside a function whose declared family is ``Result`` or ``Option``:

    value?   on ``ok(x)`` / ``some(x)``     evaluates to ``x`` and execution continues
    value?   on ``error(e)``                 returns ``error(e)`` from the ENCLOSING function immediately
    value?   on ``none``                     returns ``none`` from the enclosing function immediately

Rules enforced (each violation is its own typed ``TryError``, with a .wh-style stack frame):
  * ``?`` needs a Result or Option value                    -> ``TryNotTryable``
  * ``?`` only appears inside a function                    -> ``TryOutsideFunction``
  * a Result ``?`` needs a Result-returning function, an Option ``?`` an Option-returning one
    (they are never silently converted into each other)     -> ``TryContextMismatch``
  * the function must really return its declared family     -> ``TryReturnKindMismatch``
  * an optional ``convert_error`` (Rust's ``From``) maps the error on the early-return path ONLY; it must return a Value
                                                            -> ``TryConvertFailed``
Early return is a control-flow signal derived from ``BaseException`` on purpose: a broad ``except Exception`` in user or
stdlib code cannot swallow it. ``call_with_try`` is the function boundary - it always catches the signal, so one function's
early return never terminates its caller.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional

from whisper_lang.vm.errors import StackFrame, WhisperRuntimeError
from whisper_lang.vm.values import Option, Result, Value


class TryKind(str, Enum):
    RESULT = "Result"
    OPTION = "Option"


class TryError(WhisperRuntimeError):
    """A misuse of ``?`` (never raised for an ordinary Err/None - those are early returns, not errors)."""


class TryEarlyReturn(BaseException):
    """Control-flow signal: the enclosing function must return ``value`` now. Not an Exception on purpose."""

    def __init__(self, value: Value):
        super().__init__("early return")
        self.value = value


@dataclass(frozen=True)
class TryContext:
    """What the operator needs to know about the function it is used in."""
    kind: TryKind
    function: str = "<fn>"
    file: str = "<wh>"
    convert_error: Optional[Callable[[Value], Value]] = None


def _frame(ctx: Optional[TryContext], line: int) -> list:
    return [StackFrame(ctx.file if ctx else "<wh>", line, ctx.function if ctx else "<module>")]


def _is_value(x: Any) -> bool:
    return isinstance(x, (Option, Result)) or (hasattr(x, "format") and hasattr(x, "_hash_key"))


def try_op(value: Any, ctx: Optional[TryContext], *, line: int = 1) -> Value:
    """Evaluate ``value?`` in ``ctx``: unwrap, or raise TryEarlyReturn carrying what the function must return."""
    if ctx is None:
        raise TryError("TryOutsideFunction", "the `?` operator can only be used inside a function", _frame(None, line))
    if isinstance(value, Result):
        if ctx.kind is not TryKind.RESULT:
            raise TryError("TryContextMismatch",
                           f"`?` on a Result inside {ctx.function!r}, which returns {ctx.kind.value}; "
                           "an Option function cannot propagate a Result error", _frame(ctx, line))
        if value.ok:
            return value.value
        if ctx.convert_error is None:
            raise TryEarlyReturn(value)                       # the very same Err object travels up
        try:
            converted = ctx.convert_error(value.value)
        except TryEarlyReturn:
            raise
        except Exception as exc:
            raise TryError("TryConvertFailed", f"error conversion in {ctx.function!r} raised {type(exc).__name__}: {exc}",
                           _frame(ctx, line)) from exc
        if not _is_value(converted):
            raise TryError("TryConvertFailed", f"error conversion in {ctx.function!r} must return a Whisper value, "
                           f"got {type(converted).__name__}", _frame(ctx, line))
        raise TryEarlyReturn(Result(False, converted))
    if isinstance(value, Option):
        if ctx.kind is not TryKind.OPTION:
            raise TryError("TryContextMismatch",
                           f"`?` on an Option inside {ctx.function!r}, which returns {ctx.kind.value}; "
                           "a Result function cannot propagate `none`", _frame(ctx, line))
        if value.value is not None:
            return value.value
        raise TryEarlyReturn(value)
    raise TryError("TryNotTryable", f"`?` needs a Result or Option, found {type(value).__name__}", _frame(ctx, line))


class TryScope:
    """Handed to a function body; ``t(value)`` is the postfix ``value?``."""

    def __init__(self, ctx: TryContext):
        self.ctx = ctx

    def __call__(self, value: Any, line: int = 1) -> Value:
        return try_op(value, self.ctx, line=line)


def call_with_try(ctx: TryContext, body: Callable[..., Value], *args: Any, **kwargs: Any) -> Value:
    """Run ``body(scope, *args)`` as a function: ``?`` early-returns land here and nowhere else."""
    scope = TryScope(ctx)
    try:
        result = body(scope, *args, **kwargs)
    except TryEarlyReturn as ret:
        result = ret.value
    want = Result if ctx.kind is TryKind.RESULT else Option
    if not isinstance(result, want):
        raise TryError("TryReturnKindMismatch",
                       f"{ctx.function!r} is declared to return {ctx.kind.value} but returned {type(result).__name__}",
                       _frame(ctx, 0))
    return result


def try_function(kind: TryKind, *, convert_error: Optional[Callable[[Value], Value]] = None, file: str = "<wh>"):
    """Decorator: ``@try_function(TryKind.RESULT)`` on ``def f(t, ...)`` turns it into a function usable with ``t(x)``."""
    def deco(fn: Callable[..., Value]) -> Callable[..., Value]:
        ctx = TryContext(kind, fn.__name__, file, convert_error)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Value:
            return call_with_try(ctx, fn, *args, **kwargs)

        wrapper.try_context = ctx  # type: ignore[attr-defined]
        return wrapper
    return deco


def ok(v: Value) -> Result:
    return Result(True, v)


def err(e: Value) -> Result:
    return Result(False, e)


def some(v: Value) -> Option:
    return Option(v)


NONE = Option(None)


__all__ = ["TryKind", "TryError", "TryEarlyReturn", "TryContext", "TryScope", "try_op", "call_with_try", "try_function",
           "ok", "err", "some", "NONE"]
