"""WHISP-435: ``parallel for`` multi-core execution runtime.

Honest execution model (CPython):

* ``backend="process"`` (default when ``workers > 1``) runs chunks of
  work in separate interpreter processes via
  :class:`concurrent.futures.ProcessPoolExecutor`.  Separate processes
  have separate GILs, so CPU-bound Python work genuinely runs in
  parallel across cores.  The worker callable must be picklable
  (top-level functions pickle by reference).
* ``backend="thread"`` uses threads: great for I/O-bound work, but the
  GIL means CPU-bound Python bytecode still serializes.  It is offered
  deliberately, not masquerading as multicore.
* ``backend="sequential"`` (or ``workers=1``) is a plain loop.

>>> results = parallel_for(range(10), square)      # ordered, process pool
>>> total   = parallel_reduce(range(100), square, add, 0)

Semantics: results are aligned to input order unless
``ordered=False`` (then ``(index, value)`` pairs in completion order).
A worker exception aborts the run with :class:`ParallelForError`
carrying the exact failing input index.
"""
from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Any, Callable, Iterable, Optional

__all__ = ["parallel_for", "parallel_reduce", "ParallelForError"]


class ParallelForError(RuntimeError):
    """A worker raised on item `index`. `original` is 'TypeName: message'."""

    def __init__(self, index: int, original: str):
        super().__init__(f"worker failed at index {index}: {original}")
        self.index = index
        self.original = original


def _chunk_worker(payload):
    """Top-level (picklable) chunk runner used by the process backend.

    Returns [(ok, value_or_'Type: msg'), ...] so item indexes survive.
    """
    fn, chunk = payload
    out = []
    for item in chunk:
        try:
            out.append((True, fn(item)))
        except Exception as exc:  # surfaced in the parent with its index
            out.append((False, f"{type(exc).__name__}: {exc}"))
    return out


def _chunks(items: list, size: int):
    return [(start, items[start:start + size])
            for start in range(0, len(items), size)]


def _default_chunksize(n_items: int, workers: int) -> int:
    # ~4 chunks per worker balances overhead vs load balancing
    return max(1, -(-n_items // (workers * 4)))


def _resolve_backend(backend: str, workers: int) -> str:
    if backend == "auto":
        return "process" if workers > 1 else "sequential"
    if backend not in ("process", "thread", "sequential"):
        raise ValueError(
            f"backend must be auto/process/thread/sequential, got {backend!r}")
    return backend


def parallel_for(items: Iterable, fn: Callable, *, workers: Optional[int] = None,
                 backend: str = "auto", chunksize: Optional[int] = None,
                 ordered: bool = True) -> list:
    """Apply ``fn`` to every item, in parallel where the backend allows.

    Returns results aligned to input order (``ordered=True``), or
    ``(index, value)`` pairs in completion order (``ordered=False``).
    Raises :class:`ParallelForError` on the first worker failure
    (lowest index when ordered).
    """
    items = list(items)
    if workers is None:
        workers = os.cpu_count() or 1
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    mode = _resolve_backend(backend, workers)
    if not items or mode == "sequential" or workers == 1 and mode == "process":
        pairs = []
        for i, item in enumerate(items):
            try:
                pairs.append((i, fn(item)))
            except Exception as exc:
                raise ParallelForError(i, f"{type(exc).__name__}: {exc}") from exc
        return [v for _, v in pairs] if ordered else pairs

    if chunksize is not None and chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}")
    size = chunksize or _default_chunksize(len(items), workers)
    chunks = _chunks(items, size)
    executor_cls = ProcessPoolExecutor if mode == "process" else ThreadPoolExecutor

    collected: dict = {}
    failures: list = []
    completion: list = []
    with executor_cls(max_workers=workers) as pool:
        futures = {pool.submit(_chunk_worker, (fn, chunk)): start
                   for start, chunk in chunks}
        for fut in as_completed(futures):
            start = futures[fut]
            results = fut.result()
            for offset, (ok, value) in enumerate(results):
                idx = start + offset
                if ok:
                    collected[idx] = value
                    completion.append((idx, value))
                else:
                    failures.append((idx, value))
    if failures:
        idx, original = min(failures)
        raise ParallelForError(idx, original)
    if ordered:
        return [collected[i] for i in range(len(items))]
    return completion


def _reduce_chunk(payload):
    """Top-level (picklable) fold of one chunk from a fresh initializer."""
    fn, combine, initializer, start, chunk = payload
    acc = copy.deepcopy(initializer)
    for offset, item in enumerate(chunk):
        try:
            acc = combine(acc, fn(item))
        except Exception as exc:
            return (False, (start + offset, f"{type(exc).__name__}: {exc}"))
    return (True, acc)


def parallel_reduce(items: Iterable, fn: Callable, combine: Callable,
                    initializer: Any, *, workers: Optional[int] = None,
                    backend: str = "auto", chunksize: Optional[int] = None) -> Any:
    """Map ``fn`` in parallel and fold with ``combine`` in input order.

    ``initializer`` must be an identity for ``combine`` (``0`` for sum,
    ``1`` for product, ``[]`` for list-building with a combining
    function that appends): each chunk folds from a deep copy of it
    and the partials are folded the same way, in chunk order.
    """
    items = list(items)
    if workers is None:
        workers = os.cpu_count() or 1
    mode = _resolve_backend(backend, workers)
    if not items or mode == "sequential" or (workers == 1 and mode == "process"):
        acc = copy.deepcopy(initializer)
        for i, item in enumerate(items):
            try:
                value = fn(item)
            except Exception as exc:
                raise ParallelForError(i, f"{type(exc).__name__}: {exc}") from exc
            acc = combine(acc, value)
        return acc

    if chunksize is not None and chunksize < 1:
        raise ValueError(f"chunksize must be >= 1, got {chunksize}")
    size = chunksize or _default_chunksize(len(items), workers)
    chunks = [(s, c) for s, c in _chunks(items, size)]
    executor_cls = ProcessPoolExecutor if mode == "process" else ThreadPoolExecutor
    partials: dict = {}
    failures: list = []
    with executor_cls(max_workers=workers) as pool:
        futures = {pool.submit(_reduce_chunk, (fn, combine, initializer, s, c)): s
                   for s, c in chunks}
        for fut in as_completed(futures):
            ok, value = fut.result()
            if ok:
                partials[futures[fut]] = value
            else:
                failures.append(value)
    if failures:
        idx, original = min(failures)
        raise ParallelForError(idx, original)
    acc = copy.deepcopy(initializer)
    for start in sorted(partials):
        acc = combine(acc, partials[start])
    return acc
