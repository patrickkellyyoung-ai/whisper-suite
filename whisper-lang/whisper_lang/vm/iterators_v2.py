"""Generators and lazy iterator adapters for Whisper (WHISP-223).

    fn evens():            # a `yield` function is a generator: calling it runs NOTHING until the first item is pulled
        let n = 0
        while true: yield n; n += 2

    evens().filter(is_div3).map(square).take(100_000).collect()      # streams; never builds a 100k-element list upstream

Guarantees
  * LAZY      building a pipeline pulls nothing and calls no user function; items flow one at a time through the whole
              chain (element-by-element, not stage-by-stage); ``take(n)`` never pulls an (n+1)th item from its source.
  * CLEAN     closing a chain (explicitly, after ``take`` finishes, after an early-exit terminal such as ``first`` /
              ``any`` / ``find``, or when a user function raises) runs the ``finally`` blocks of every generator in it,
              deterministically, upstream-last - the iterator analogue of scope-exit drops.
  * OWNED     adapters take ownership of their source (Rust semantics): using a source after it was moved into an adapter,
              or consuming an iterator twice with terminal operations, is an ``IteratorError``, never silent data loss.
  * BOUNDED   memory is O(1) per stage (``chunks`` buffers n items); chains deeper than ``MAX_CHAIN_DEPTH`` are refused with
              a clean error instead of a RecursionError.
Single-threaded by design: an iterator must not be pulled from two threads at once.
"""
from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, Iterable, Iterator, Optional

from whisper_lang.vm import values as V

MAX_CHAIN_DEPTH = 400
_MISSING = object()


class IteratorError(Exception):
    """Misuse of an iterator or adapter; ``code`` is one of the E_ITER_* codes."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code, self.message = code, message


def _callable(fn: Any, what: str) -> Callable:
    if not callable(fn):
        raise IteratorError("E_ITER_ARG", f"{what} must be callable, got {type(fn).__name__}")
    return fn


def _count(n: Any, what: str, minimum: int = 0) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < minimum:
        raise IteratorError("E_ITER_ARG", f"{what} must be an integer >= {minimum}, got {n!r}")
    return n


class Lazy:
    """A single-pass lazy iterator with chainable adapters and consuming terminal operations."""

    def __init__(self, iterable: Iterable, *, _upstream: Optional["Lazy"] = None):
        try:
            self._it: Iterator = iter(iterable)
        except TypeError as exc:
            raise IteratorError("E_ITER_ARG", f"not iterable: {type(iterable).__name__}") from exc
        self._moved = False
        self._depth = (_upstream._depth + 1) if _upstream is not None else 0
        if self._depth > MAX_CHAIN_DEPTH:
            raise IteratorError("E_ITER_DEPTH", f"adapter chain deeper than {MAX_CHAIN_DEPTH}")

    # -- protocol -------------------------------------------------------------------------------------------
    def __iter__(self) -> "Lazy":
        return self

    def __next__(self) -> Any:
        if self._moved:
            raise IteratorError("E_ITER_MOVED", "this iterator was moved into an adapter or consumed; use the adapter instead")
        return next(self._it)

    def _own(self) -> Iterator:
        """Take ownership of the underlying iterator (adapters and terminals call this exactly once)."""
        if self._moved:
            raise IteratorError("E_ITER_MOVED", "this iterator was already moved into an adapter or consumed")
        self._moved = True
        return self._it

    def _close_raw(self) -> None:
        close = getattr(self._it, "close", None)
        if close is not None:
            close()

    def close(self) -> None:
        """Run the cleanup of this iterator and everything upstream of it. Idempotent."""
        self._moved = True
        self._close_raw()

    def __enter__(self) -> "Lazy":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _adapt(self, make: Callable[[Iterator], Iterator]) -> "Lazy":
        src = self._own()

        def run() -> Iterator:
            try:
                yield from make(src)
            finally:
                self._close_raw()                      # upstream cleanup after the adapter finishes, fails, or is closed

        return Lazy(run(), _upstream=self)

    # -- adapters (all lazy) -----------------------------------------------------------------------------------
    def map(self, fn: Callable) -> "Lazy":
        _callable(fn, "map function")
        return self._adapt(lambda src: (fn(x) for x in src))

    def filter(self, pred: Callable) -> "Lazy":
        _callable(pred, "filter predicate")
        return self._adapt(lambda src: (x for x in src if pred(x)))

    def take(self, n: int) -> "Lazy":
        _count(n, "take count")

        def make(src: Iterator) -> Iterator:
            remaining = n
            if remaining == 0:
                return
            for x in src:
                yield x
                remaining -= 1
                if remaining == 0:
                    return                               # never pull an (n+1)th item

        return self._adapt(make)

    def skip(self, n: int) -> "Lazy":
        _count(n, "skip count")

        def make(src: Iterator) -> Iterator:
            for _ in range(n):
                if next(src, _MISSING) is _MISSING:
                    return
            yield from src

        return self._adapt(make)

    def take_while(self, pred: Callable) -> "Lazy":
        _callable(pred, "take_while predicate")

        def make(src: Iterator) -> Iterator:
            for x in src:
                if not pred(x):
                    return                               # the first failing item is consumed, as in Rust
                yield x

        return self._adapt(make)

    def skip_while(self, pred: Callable) -> "Lazy":
        _callable(pred, "skip_while predicate")

        def make(src: Iterator) -> Iterator:
            for x in src:
                if not pred(x):
                    yield x
                    break
            yield from src

        return self._adapt(make)

    def enumerate(self, start: int = 0) -> "Lazy":
        _count(start, "enumerate start", minimum=-(2 ** 63))
        return self._adapt(lambda src: ((i, x) for i, x in enumerate(src, start)))

    def inspect(self, fn: Callable) -> "Lazy":
        _callable(fn, "inspect function")

        def make(src: Iterator) -> Iterator:
            for x in src:
                fn(x)
                yield x

        return self._adapt(make)

    def step_by(self, step: int) -> "Lazy":
        _count(step, "step", minimum=1)

        def make(src: Iterator) -> Iterator:
            first = next(src, _MISSING)
            while first is not _MISSING:
                yield first
                for _ in range(step - 1):
                    if next(src, _MISSING) is _MISSING:
                        return
                first = next(src, _MISSING)

        return self._adapt(make)

    def chunks(self, n: int) -> "Lazy":
        _count(n, "chunk size", minimum=1)

        def make(src: Iterator) -> Iterator:
            buf: list = []
            for x in src:
                buf.append(x)
                if len(buf) == n:
                    yield buf
                    buf = []
            if buf:
                yield buf

        return self._adapt(make)

    def flat_map(self, fn: Callable) -> "Lazy":
        _callable(fn, "flat_map function")

        def make(src: Iterator) -> Iterator:
            for x in src:
                inner = fn(x)
                if isinstance(inner, Lazy):
                    inner_it = inner._own()
                    try:
                        yield from inner_it
                    finally:
                        inner._close_raw()
                else:
                    yield from inner

        return self._adapt(make)

    def zip(self, other: Any) -> "Lazy":
        other_l = other if isinstance(other, Lazy) else Lazy(other)
        other_it = other_l._own()

        def make(src: Iterator) -> Iterator:
            try:
                for a in src:
                    b = next(other_it, _MISSING)
                    if b is _MISSING:
                        return
                    yield (a, b)
            finally:
                other_l._close_raw()

        return self._adapt(make)

    def chain(self, other: Any) -> "Lazy":
        other_l = other if isinstance(other, Lazy) else Lazy(other)
        other_it = other_l._own()

        def make(src: Iterator) -> Iterator:
            try:
                yield from src
                yield from other_it
            finally:
                other_l._close_raw()

        return self._adapt(make)

    # -- terminal operations (consume the iterator; always run cleanup, even on error) ------------------------------
    def _run(self, body: Callable[[Iterator], Any]) -> Any:
        it = self._own()
        try:
            return body(it)
        finally:
            self._close_raw()

    def collect(self) -> list:
        return self._run(list)

    def collect_wlist(self) -> V.List:
        return self._run(lambda it: V.wlist(list(it)))

    def for_each(self, fn: Callable) -> None:
        _callable(fn, "for_each function")

        def body(it: Iterator) -> None:
            for x in it:
                fn(x)

        self._run(body)

    def fold(self, init: Any, fn: Callable) -> Any:
        _callable(fn, "fold function")
        return self._run(lambda it: functools.reduce(fn, it, init))

    def sum(self, start: Any = 0) -> Any:
        def body(it: Iterator) -> Any:
            acc = start
            for x in it:
                acc = acc + x
            return acc

        return self._run(body)

    def count(self) -> int:
        def body(it: Iterator) -> int:
            n = 0
            for _ in it:
                n += 1
            return n

        return self._run(body)

    def first(self, default: Any = None) -> Any:
        return self._run(lambda it: next(it, default))

    def nth(self, n: int, default: Any = None) -> Any:
        _count(n, "nth index")

        def body(it: Iterator) -> Any:
            for _ in range(n):
                if next(it, _MISSING) is _MISSING:
                    return default
            return next(it, default)

        return self._run(body)

    def last(self, default: Any = None) -> Any:
        def body(it: Iterator) -> Any:
            out = default
            for out in it:
                pass
            return out

        return self._run(body)

    def any(self, pred: Callable) -> bool:
        _callable(pred, "any predicate")
        return self._run(lambda it: any(pred(x) for x in it))

    def all(self, pred: Callable) -> bool:
        _callable(pred, "all predicate")
        return self._run(lambda it: all(pred(x) for x in it))

    def find(self, pred: Callable, default: Any = None) -> Any:
        _callable(pred, "find predicate")
        return self._run(lambda it: next((x for x in it if pred(x)), default))

    def min(self, key: Optional[Callable] = None, default: Any = None) -> Any:
        return self._run(lambda it: min(it, key=key, default=default))

    def max(self, key: Optional[Callable] = None, default: Any = None) -> Any:
        return self._run(lambda it: max(it, key=key, default=default))


# ----------------------------------------------------------------------------------------------- constructors
def lazy(iterable: Iterable) -> Lazy:
    return Lazy(iterable)


def generator(fn: Callable) -> Callable[..., Lazy]:
    """Turn a ``yield`` function into a Whisper generator: calling it returns a Lazy; the body runs only on demand."""
    if not inspect.isgeneratorfunction(fn):
        raise IteratorError("E_NOT_GENERATOR", f"{getattr(fn, '__name__', fn)!r} contains no `yield`")

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Lazy:
        return Lazy(fn(*args, **kwargs))

    return wrapper


def count_from(start: int = 0, step: int = 1) -> Lazy:
    def gen() -> Iterator:
        n = start
        while True:
            yield n
            n += step

    return Lazy(gen())


def lazy_range(start: int, stop: Optional[int] = None, step: int = 1) -> Lazy:
    if step == 0:
        raise IteratorError("E_ITER_ARG", "range step must not be 0")
    return Lazy(range(start, stop, step) if stop is not None else range(start))


def repeat(value: Any, times: Optional[int] = None) -> Lazy:
    if times is not None:
        _count(times, "repeat count")

    def gen() -> Iterator:
        n = 0
        while times is None or n < times:
            yield value
            n += 1

    return Lazy(gen())


def iterate(fn: Callable, seed: Any) -> Lazy:
    _callable(fn, "iterate function")

    def gen() -> Iterator:
        x = seed
        while True:
            yield x
            x = fn(x)

    return Lazy(gen())


def empty() -> Lazy:
    return Lazy(())


def once(value: Any) -> Lazy:
    return Lazy((value,))


def from_wlist(wlist: V.List) -> Lazy:
    if not isinstance(wlist, V.List):
        raise IteratorError("E_ITER_ARG", f"expected a Whisper List, got {type(wlist).__name__}")
    return Lazy(wlist.items)


__all__ = ["Lazy", "IteratorError", "MAX_CHAIN_DEPTH", "lazy", "generator", "count_from", "lazy_range", "repeat", "iterate",
           "empty", "once", "from_wlist"]
