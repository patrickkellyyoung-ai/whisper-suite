"""WHISP-435 acceptance: parallel for runtime (process/thread/sequential).

Run: python tests/v02/test_whisp_435_parallel_for.py
"""
from __future__ import annotations

import os
import sys
import time
from operator import add, mul
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.parallel_for import (  # noqa: E402
    ParallelForError, parallel_for, parallel_reduce,
)


# --- top-level workers (picklable by reference for the process pool) ---
def _square(x):
    return x * x


def _pid_and_value(x):
    time.sleep(0.05)  # hold the worker so the pool spreads chunks over processes
    return (os.getpid(), x)


def _boom_at_13(x):
    if x == 13:
        raise ValueError("unlucky thirteen")
    return x * 2


def _spin(x):
    total = 0
    for i in range(20000):
        total += i * i
    return total + x


def _sleepy(x):
    time.sleep(0.02)
    return x + 1


def test_all_backends_agree_ordered():
    expected = [x * x for x in range(50)]
    for backend in ("sequential", "thread", "process"):
        got = parallel_for(range(50), _square, workers=2, backend=backend)
        assert got == expected, backend
    got = parallel_for(range(50), _square, workers=1)  # auto -> sequential
    assert got == expected


def test_process_backend_really_multiprocess():
    pids = parallel_for(range(24), _pid_and_value, workers=3,
                        backend="process", chunksize=2)
    assert [v for _, v in pids] == list(range(24))  # order preserved
    distinct = {pid for pid, _ in pids}
    assert len(distinct) >= 2, distinct
    assert os.getpid() not in distinct  # work happened in children


def test_unordered_returns_all_indexes():
    pairs = parallel_for(range(20), _square, workers=3,
                         backend="thread", ordered=False)
    assert sorted(i for i, _ in pairs) == list(range(20))
    assert all(v == i * i for i, v in pairs)


def test_worker_exception_carries_index():
    for backend in ("sequential", "thread", "process"):
        try:
            parallel_for(range(30), _boom_at_13, workers=2, backend=backend)
        except ParallelForError as e:
            assert e.index == 13, (backend, e.index, e.original)
            assert "unlucky thirteen" in e.original and "ValueError" in e.original
        else:
            raise AssertionError(f"expected ParallelForError ({backend})")


def test_parallel_reduce_matches_sequential():
    total = parallel_reduce(range(101), _square, add, 0, workers=3, backend="process")
    assert total == sum(x * x for x in range(101))
    prod = parallel_reduce(range(1, 10), lambda x: x, mul, 1, workers=2, backend="thread")
    # note: lambda is fine for threads; identity initializer=1
    assert prod == 362880
    lst = parallel_reduce(range(10), _square, lambda acc, v: acc + [v], [],
                          workers=2, backend="sequential")
    assert lst == [x * x for x in range(10)]


def test_reduce_exception_index():
    try:
        parallel_reduce(range(30), _boom_at_13, add, 0, workers=2, backend="thread")
    except ParallelForError as e:
        assert e.index == 13
    else:
        raise AssertionError("expected ParallelForError from reduce")


def test_empty_and_single():
    assert parallel_for([], _square, workers=3, backend="process") == []
    assert parallel_for([5], _square, workers=3, backend="process") == [25]
    assert parallel_reduce([], _square, add, 0, backend="process") == 0


def test_validation_errors():
    for fn in (
        lambda: parallel_for([1], _square, workers=0),
        lambda: parallel_for([1, 2, 3], _square, workers=2, backend="quantum"),
        lambda: parallel_for([1, 2, 3], _square, workers=2, backend="thread", chunksize=0),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


def test_thread_sleep_overlap():
    start = time.perf_counter()
    got = parallel_for(range(8), _sleepy, workers=4, backend="thread")
    elapsed = time.perf_counter() - start
    assert got == [x + 1 for x in range(8)]
    # 8 x 20ms sleeps on 4 threads ~ 2 waves << serial 160ms (generous bound)
    assert elapsed < 0.15, elapsed


def test_large_range_equivalence_and_chunks():
    data = list(range(500))
    got = parallel_for(data, _square, workers=4, backend="process", chunksize=7)
    assert got == [x * x for x in data]
    got1 = parallel_for(data, _square, workers=4, backend="process", chunksize=1)
    assert got1 == got


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-435 PASS: parallel for ({len(tests)} tests) - process pool is "
          "multi-pid/GIL-free, ordered results, indexed errors")
    print("WHISP435_PARALLEL_FOR_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
