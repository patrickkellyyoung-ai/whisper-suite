"""WHISP-538: ``ui.state`` - reactive store triggering automatic re-render.

A tiny reactive system in the spirit of signals:

>>> count = state(0)
... doubled = computed(lambda: count.get() * 2)
... count.set(21)
... doubled.get()
42

* :class:`State` holds a value; ``set`` notifies subscribers only when
  the value actually changes (or with ``force=True``).
* ``subscribe(fn, selector=...)`` observes a slice of the value and
  fires only when that slice changes; returns an unsubscribe callable.
* :class:`Computed` derives values with automatic dependency tracking
  (whatever ``.get()``\\ s run inside its function become its deps,
  re-tracked on every evaluation, so conditional dependencies work).
* :class:`Effect` re-runs a side-effecting function when its tracked
  dependencies change.
* ``batch()`` defers all notifications to the end of the block and
  coalesces them (each subscriber fires at most once).
* :func:`mount` wires a render function to a ``std.ui`` Renderer:
  tracked state reads re-render automatically, patches accumulate in
  ``app.patches_log``.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, Optional

from whisper_lang.ui.core import Renderer

__all__ = ["State", "state", "Computed", "computed", "Effect", "effect",
           "batch", "mount", "ReactiveApp"]

# --------------------------------------------------------------------------
# tracking / batching machinery
# --------------------------------------------------------------------------
_tracker_stack: list = []
_batch_depth = 0
_pending: list = []          # States dirtied inside a batch, in set() order
_pending_set: set = set()


def _track(state: "State"):
    if _tracker_stack:
        _tracker_stack[-1].add(state)


class _Computation:
    """One tracked evaluation ( backs Computed and Effect )."""

    def __init__(self, fn: Callable, on_change: Callable):
        self._fn = fn
        self._on_change = on_change
        self._deps: set = set()
        self._disposed = False
        self._evaluating = False

    def evaluate(self):
        if self._disposed:
            raise RuntimeError("computation disposed")
        if self._evaluating:
            raise RuntimeError("circular reactive dependency detected")
        self._evaluating = True
        new_deps: set = set()
        _tracker_stack.append(new_deps)
        try:
            result = self._fn()
        finally:
            _tracker_stack.pop()
            self._evaluating = False
        for dep in self._deps - new_deps:
            dep._dependents.discard(self)
        for dep in new_deps - self._deps:
            dep._dependents.add(self)
        self._deps = new_deps
        return result

    def _source_changed(self):
        self._on_change()

    def dispose(self):
        for dep in self._deps:
            dep._dependents.discard(self)
        self._deps = set()
        self._disposed = True


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
class State:
    __slots__ = ("_value", "_subs", "_dependents")

    def __init__(self, initial=None):
        self._value = initial
        self._subs: list = []        # [fn, selector, last, equals]
        self._dependents: set = set()

    def get(self):
        _track(self)
        return self._value

    @property
    def value(self):
        return self.get()

    @value.setter
    def value(self, new):
        self.set(new)

    def set(self, new, force: bool = False) -> None:
        if not force and new == self._value:
            return
        self._value = new
        if _batch_depth > 0:
            if id(self) not in _pending_set:
                _pending_set.add(id(self))
                _pending.append(self)
            for dep in list(self._dependents):
                dep._source_changed()   # marks computeds dirty; subs deferred
            return
        self._notify()

    def update(self, fn: Callable):
        self.set(fn(self._value))
        return self._value

    def _notify(self):
        for sub in list(self._subs):
            fn, selector, last, equals = sub
            current = selector(self._value) if selector else self._value
            if not equals(last, current):
                sub[2] = current
                fn(current)
        for dep in list(self._dependents):
            dep._source_changed()

    def subscribe(self, fn: Callable, selector: Callable = None,
                  equals: Callable = None) -> Callable:
        """Observe (a slice of) the value; returns an unsubscribe callable."""
        eq = equals or (lambda a, b: a == b)
        initial = selector(self._value) if selector else self._value
        entry = [fn, selector, initial, eq]
        self._subs.append(entry)

        def unsubscribe():
            if entry in self._subs:
                self._subs.remove(entry)

        return unsubscribe

    def __repr__(self):
        return f"State({self._value!r})"


def state(initial=None) -> State:
    return State(initial)


@contextmanager
def batch():
    """Defer/coalesce notifications until the outermost batch exits."""
    global _batch_depth
    _batch_depth += 1
    try:
        yield
    finally:
        _batch_depth -= 1
        if _batch_depth == 0:
            while _pending:
                pending = _pending[:]
                _pending.clear()
                _pending_set.clear()
                for st in pending:
                    st._notify()


# --------------------------------------------------------------------------
# Computed & Effect
# --------------------------------------------------------------------------
class Computed:
    __slots__ = ("_comp", "_value", "_dirty", "_subs", "_dependents")

    def __init__(self, fn: Callable):
        self._subs: list = []
        self._dependents: set = set()
        self._value = None
        self._dirty = True
        self._comp = _Computation(fn, self._refresh)

        def _init():
            self._value = self._comp.evaluate()
            self._dirty = False

        _init()

    def _refresh(self):
        if _batch_depth > 0:
            self._dirty = True
            return
        self._recompute()

    def _recompute(self):
        old = self._value
        self._value = self._comp.evaluate()
        self._dirty = False
        if self._value != old:
            for fn in list(self._subs):
                fn(self._value)
            for dep in list(self._dependents):
                dep._source_changed()

    def get(self):
        _track_computed(self)
        if not self._dirty:
            for dep in self._comp._deps:
                if isinstance(dep, Computed) and dep._dirty:
                    self._dirty = True
                    break
        if self._dirty:
            self._recompute()
        return self._value

    @property
    def value(self):
        return self.get()

    def subscribe(self, fn: Callable) -> Callable:
        self._subs.append(fn)

        def unsubscribe():
            if fn in self._subs:
                self._subs.remove(fn)

        return unsubscribe

    def dispose(self):
        self._comp.dispose()
        self._subs.clear()


def _track_computed(comp: Computed):
    # Computeds participate in tracking through a shim: dependents that
    # read a computed must refresh when it changes. We model that by
    # registering the reader on the computed itself.
    if _tracker_stack:
        _tracker_stack[-1].add(comp)  # type: ignore[arg-type]


def computed(fn: Callable) -> Computed:
    return Computed(fn)


class Effect:
    def __init__(self, fn: Callable):
        self._comp = _Computation(fn, self._rerun)
        self._comp.evaluate()

    def _rerun(self):
        if _batch_depth > 0:
            self._dirty = True
            return
        self._comp.evaluate()

    _dirty = False

    def dispose(self):
        self._comp.dispose()


def effect(fn: Callable) -> Effect:
    return Effect(fn)


# --------------------------------------------------------------------------
# mount: render function + automatic re-render
# --------------------------------------------------------------------------
class ReactiveApp:
    def __init__(self, render_fn: Callable):
        self._renderer = Renderer()
        self.patches_log: list = []
        self._render_fn = render_fn
        self._effect = Effect(self._render_once)

    def _render_once(self):
        tree = self._render_fn()
        patches = self._renderer.render(tree)
        self.patches_log.extend(patches)
        return tree

    @property
    def tree(self):
        return self._renderer.tree

    def html(self) -> str:
        return self._renderer.html()

    def dispose(self):
        self._effect.dispose()


def mount(render_fn: Callable) -> ReactiveApp:
    return ReactiveApp(render_fn)
