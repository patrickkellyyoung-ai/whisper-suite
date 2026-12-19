"""WHISP-466 acceptance: parallel-for multi-core speedup verification.

Verifies the WHISP parallel-for runtime (``vm.parallel_for``):
backend parity (sequential/thread/process produce identical ordered
results), unordered completion pairs, lowest-index error reporting,
``parallel_reduce`` equivalence, argument validation — and a real
multi-core speedup: on CPU-bound work the process backend with 4
workers must beat sequential by a measured margin (host-dependent,
so the gate is a conservative fraction of sequential time, with the
achieved speedup printed in the PASS line).
"""
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.parallel_for import (  # noqa: E402
    ParallelForError, parallel_for, parallel_reduce,
)


def _busy(n: int) -> int:
    total = 0
    for i in range(n):
        total = (total + i * i) % 1000003
    return total


def _expected(n: int) -> int:
    total = 0
    for i in range(n):
        total = (total + i * i) % 1000003
    return total


def test_backend_parity_ordered_results():
    items = [10, 200, 30, 4000, 5]
    expected = [_expected(n) for n in items]
    assert parallel_for(items, _busy, workers=1, backend="sequential") == expected
    assert parallel_for(items, _busy, workers=2, backend="thread") == expected
    assert parallel_for(items, _busy, workers=2, backend="process") == expected
    assert parallel_for(items, _busy, workers=2) == expected  # auto -> process


def test_unordered_pairs_cover_all_indices():
    items = list(range(50))
    pairs = parallel_for(items, lambda x: x * x, workers=4,
                         backend="thread", ordered=False)
    assert sorted(idx for idx, _ in pairs) == list(range(50))
    assert dict(pairs) == {i: i * i for i in range(50)}


def test_lowest_index_error_wins():
    def fail_at_2_and_5(x):
        if x in (2, 5):
            raise ValueError(f"bad {x}")
        return x

    with pytest.raises(ParallelForError) as caught:
        parallel_for(list(range(10)), fail_at_2_and_5, workers=3,
                     backend="thread")
    assert caught.value.index == 2

    with pytest.raises(ParallelForError) as caught2:
        parallel_for(list(range(10)), fail_at_2_and_5, workers=1,
                     backend="sequential")
    assert caught2.value.index == 2


def _square(x):
    return x * x


def _add(a, b):
    return a + b


def test_parallel_reduce_matches_sequential():
    items = list(range(1000))
    expected = sum(i * i for i in items)
    result = parallel_reduce(items, _square, _add,
                             0, workers=4, backend="process")
    assert result == expected
    assert parallel_reduce([], _square, _add, 7,
                           backend="sequential") == 7


def test_validation_and_empty():
    assert parallel_for([], _busy, workers=4) == []
    with pytest.raises(ValueError):
        parallel_for([1], _busy, workers=0)
    with pytest.raises(ValueError):
        parallel_for([1], _busy, backend="quantum")
    with pytest.raises(ValueError):
        parallel_for([1, 2], _busy, workers=2, backend="thread", chunksize=0)


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs at least 2 cores")
def test_process_backend_speedup_measure():
    items = [2_000_000] * 16
    workers = min(4, os.cpu_count() or 1)

    start = time.perf_counter()
    sequential = parallel_for(items, _busy, workers=1, backend="sequential")
    seq_s = time.perf_counter() - start

    start = time.perf_counter()
    parallel = parallel_for(items, _busy, workers=workers, backend="process")
    par_s = time.perf_counter() - start

    assert parallel == sequential  # same answers, faster path
    speedup = seq_s / par_s if par_s > 0 else 0.0
    print(f"parallel_for speedup: seq={seq_s:.2f}s par({workers}w)={par_s:.2f}s "
          f"x{speedup:.2f}")
    # Conservative gate: even with spawn overhead and host load, the
    # process backend must finish meaningfully sooner than sequential.
    assert par_s < seq_s * 0.65, (
        f"expected process backend speedup, got seq={seq_s:.2f}s par={par_s:.2f}s")
    assert speedup > 1.5


def test_thread_backend_correctness_no_speedup_claim():
    # Threads share the GIL: correctness is required, speedup is not.
    items = [50_000] * 8
    threaded = parallel_for(items, _busy, workers=4, backend="thread")
    assert threaded == [_expected(50_000)] * 8


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("PASS: backend parity, error semantics, and measured multi-core speedup")
        print("WHISP-466 PASS: parallel-for multi-core speedup verification test")
    raise SystemExit(rc)
