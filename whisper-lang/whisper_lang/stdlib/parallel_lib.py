"""Whisper parallel.map/reduce over the existing multi-core VM runtime.

Process workers (default) have separate GILs and require picklable callables and
items; thread workers support closures and I/O, not parallel Python bytecode.
Inputs are materialized by the shared runtime. map preserves input order.
reduce requires an associative combiner and an explicit identity initializer;
it folds chunk partials in input order, not an arbitrary non-associative fold.
"""
from __future__ import annotations

import sys

if __name__ == "__main__" and __package__ in (None, ""):
    sys.path.pop(0)
    import os
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pathlib import Path

from whisper_lang.vm.parallel_for import ParallelForError, parallel_for, parallel_reduce
from whisper_lang.vm.values import List

__all__ = ["map", "reduce", "ParallelForError"]


def _identity(value):
    return value


def _options(workers, backend, chunksize):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if backend not in ("auto", "process", "thread", "sequential"):
        raise ValueError("backend must be auto, process, thread or sequential")
    if chunksize is not None and (isinstance(chunksize, bool) or not isinstance(chunksize, int) or chunksize < 1):
        raise ValueError("chunksize must be a positive integer")
    return {"workers": workers, "backend": backend, "chunksize": chunksize}


def _items(items):
    if isinstance(items, List):
        return items.items
    if isinstance(items, (str, bytes, dict)):
        raise TypeError("items must be an iterable of items, not text or a mapping")
    return items


def map(items, fn, *, workers=2, backend="auto", chunksize=None):
    """Ordered Python list; worker failures retain the input index."""
    if not callable(fn):
        raise TypeError("fn must be callable")
    options = _options(workers, backend, chunksize)
    return parallel_for(_items(items), fn, **options)


def reduce(items, fn, initializer, *, mapper=_identity, workers=2, backend="auto", chunksize=None):
    """Parallel associative fold with an explicit identity and optional mapper."""
    if not callable(fn) or not callable(mapper):
        raise TypeError("combiner and mapper must be callable")
    options = _options(workers, backend, chunksize)
    return parallel_reduce(_items(items), mapper, fn, initializer, **options)


EXPORTS = {name: globals()[name] for name in __all__}


def main():
    import pytest
    root = Path(__file__).resolve().parents[2]
    previous = Path.cwd()
    os.chdir(root)
    try:
        result = pytest.main([str(root / "tests" / "v03" / "test_whisp_436_parallel.py"), "-q"])
    finally:
        os.chdir(previous)
    if result == 0:
        print("WHISP436_PARALLEL_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
