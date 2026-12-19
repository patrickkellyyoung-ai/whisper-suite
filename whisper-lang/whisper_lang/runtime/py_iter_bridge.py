"""WHISP-402: Python iterator/generator <-> Whisper lazy iterator bridge.

``LazyIter`` wraps a Python iterable or generator and pulls exactly
one element per ``next()`` — nothing is prefetched or materialised, so
infinite streams are safe. Lazy combinators (``map``/``filter``/
``take``/``skip``/``flat_map``) return new ``LazyIter`` views over the
same pull-based source. Elements cross the boundary through the v1
marshal conversions (``py_marshal.to_whisper``/``to_python``), so VM
values arrive as native Python values on the Python side and vice
versa. ``close()`` propagates to the underlying generator (running its
``finally`` blocks) and is idempotent; elements after exhaustion raise
``StopIteration`` as usual.
"""
from __future__ import annotations

from whisper_lang.runtime.py_marshal import MarshalError as _MarshalError
from whisper_lang.runtime.py_marshal import to_python as _to_python
from whisper_lang.runtime.py_marshal import to_whisper as _to_whisper
from whisper_lang.vm.values import Bool, Float, Int, List as _VMList, Str, Struct


def _native(value):
    """VM value (or v1 wrapper) -> plain Python value, recursively."""
    if isinstance(value, Int):
        return value.n
    if isinstance(value, Float):
        return value.n
    if isinstance(value, Bool):
        return value.n
    if isinstance(value, Str):
        return value.text
    if isinstance(value, _VMList):
        return [_native(v) for v in value.items]
    if isinstance(value, Struct):
        return {k: _native(v) for k, v in value.fields}
    try:
        return _to_python(value)
    except _MarshalError:
        return value


class IterBridgeError(TypeError):
    pass


class LazyIter:
    """One-at-a-time pull iterator with optional Whisper-side boxing."""

    def __init__(self, iterable, *, box: bool = False, errors: str = "raise"):
        if errors not in ("raise", "stop"):
            raise IterBridgeError(f"errors must be 'raise' or 'stop', got {errors!r}")
        try:
            self._iterator = iter(iterable)
        except TypeError as exc:
            raise IterBridgeError(
                f"object of type {type(iterable).__name__} is not iterable") from exc
        self._box = box
        self._errors = errors
        self._exhausted = False
        self._closed = False
        self.yielded = 0  # elements delivered so far (diagnostics/tests)

    # -- iterator protocol ------------------------------------------------------
    def __iter__(self):
        return self

    def __next__(self):
        if self._exhausted or self._closed:
            raise StopIteration
        try:
            value = next(self._iterator)
        except StopIteration:
            self._exhausted = True
            raise
        except Exception as exc:
            self._exhausted = True
            if self._errors == "stop":
                raise StopIteration from exc
            raise IterBridgeError(
                f"source iterator raised {type(exc).__name__}: {exc}") from exc
        self.yielded += 1
        return _to_whisper(value) if self._box else value

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- lifecycle ---------------------------------------------------------------
    @property
    def exhausted(self) -> bool:
        return self._exhausted

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        close = getattr(self._iterator, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # generator finally errors surface here
                raise IterBridgeError(
                    f"closing source raised {type(exc).__name__}: {exc}") from exc

    # -- lazy combinators ----------------------------------------------------------
    def map(self, fn) -> "LazyIter":
        def gen():
            for value in self:
                yield fn(value)
        return LazyIter(gen())

    def filter(self, pred) -> "LazyIter":
        def gen():
            for value in self:
                if pred(value):
                    yield value
        return LazyIter(gen())

    def take(self, n: int) -> "LazyIter":
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise IterBridgeError(f"take count must be a non-negative int, got {n!r}")

        def gen():
            remaining = n
            while remaining > 0:
                try:
                    value = next(self)
                except StopIteration:
                    return
                remaining -= 1
                yield value
        return LazyIter(gen())

    def skip(self, n: int) -> "LazyIter":
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise IterBridgeError(f"skip count must be a non-negative int, got {n!r}")

        def gen():
            remaining = n
            for value in self:
                if remaining > 0:
                    remaining -= 1
                    continue
                yield value
        return LazyIter(gen())

    def flat_map(self, fn) -> "LazyIter":
        def gen():
            for value in self:
                inner = fn(value)
                try:
                    inner_iter = iter(inner)
                except TypeError as exc:
                    raise IterBridgeError(
                        f"flat_map function returned non-iterable "
                        f"{type(inner).__name__}") from exc
                yield from inner_iter
        return LazyIter(gen())

    # -- terminal operations ---------------------------------------------------------
    def collect(self, limit: int | None = None) -> list:
        """Pull elements into a list; ``limit`` stops early without
        consuming beyond it (the iterator stays usable afterwards)."""
        out = []
        for value in self:
            out.append(value)
            if limit is not None and len(out) >= limit:
                break
        return out

    def first(self, default=None):
        try:
            return next(self)
        except StopIteration:
            return default

    def count(self) -> int:
        return sum(1 for _ in self)


def to_lazy_iter(iterable, **kwargs) -> LazyIter:
    return LazyIter(iterable, **kwargs)


def from_whisper_iter(source) -> "Iterator":
    """Yield Python values from a Whisper-side iterable, lazily.

    Accepts a ``LazyIter``, any Python iterable/generator, a zero-arg
    callable returning an iterable (VM closure shape), or a VM ``List``
    value. Elements are converted with the v1 ``to_python`` marshal.
    """
    if callable(source) and not hasattr(source, "__next__") \
            and not isinstance(source, (list, tuple, dict, str)):
        source = source()
    if isinstance(source, LazyIter):
        iterable = source
    else:
        try:
            iterable = iter(source)
        except TypeError as exc:
            # VM List values expose .items rather than __iter__ in some builds.
            items = getattr(source, "items", None)
            if items is None:
                raise IterBridgeError(
                    f"cannot iterate {type(source).__name__} as a Whisper iterator") from exc
            iterable = iter(items)

    def gen():
        for value in iterable:
            yield _native(value)

    return gen()
