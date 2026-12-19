"""Actual process PIDs, concurrent barriers, ordered folds and Whisper imports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import operator
import os
import threading
import time

import pytest
from whisper_lang.stdlib import parallel_lib as parallel


def square(value):
    return value * value


def square_pid(value):
    time.sleep(0.05)
    return os.getpid(), square(value)


def failing(value):
    if value in (1, 3):
        raise ValueError(f"cannot handle {value}")
    return square(value)


def test_real_process_workers_and_ordered_results():
    rows = parallel.map(range(8), square_pid, workers=2, chunksize=1)
    assert [value for _, value in rows] == [square(i) for i in range(8)]
    assert all(pid != os.getpid() for pid, _ in rows)
    assert 1 <= len({pid for pid, _ in rows}) <= 2


def test_thread_closures_actually_run_concurrently():
    barrier = threading.Barrier(2)
    def work(value):
        barrier.wait(timeout=3)
        return threading.get_ident(), value + 1
    rows = parallel.map([1, 2], work, workers=2, backend="thread", chunksize=1)
    assert [value for _, value in rows] == [2, 3]
    assert len({identity for identity, _ in rows}) == 2


def test_real_process_associative_reduce_and_ordered_string_fold():
    assert parallel.reduce(range(1, 6), operator.add, 0, mapper=square, workers=2, chunksize=2) == 55
    assert parallel.reduce([2, 3, 4], operator.mul, 1, workers=2) == 24
    assert parallel.reduce(["a", "b", "c", "d"], operator.add, "", workers=2, chunksize=2) == "abcd"


def test_indexed_worker_errors_and_sequential_empty_inputs():
    with pytest.raises(parallel.ParallelForError) as error:
        parallel.map([0, 1, 2, 3], failing, workers=2, backend="thread", chunksize=1)
    assert error.value.index == 1 and "cannot handle 1" in error.value.original
    assert parallel.map([], square, workers=1) == []
    assert parallel.reduce([], operator.add, 0, workers=1) == 0
    assert parallel.map([2, 3], square, workers=1) == [4, 9]


def test_invalid_options_rejected_before_execution_even_on_empty_inputs():
    for options in ({"workers": True}, {"workers": 0}, {"workers": 1.5}, {"chunksize": True},
                    {"chunksize": 0}, {"backend": "unknown"}):
        with pytest.raises(ValueError):
            parallel.map([], square, **options)
        with pytest.raises(ValueError):
            parallel.reduce([], operator.add, 0, **options)
    with pytest.raises(TypeError):
        parallel.map([], None)
    with pytest.raises(TypeError):
        parallel.map("abc", square)


def test_standalone_whisper_source_uses_parallel_registry():
    from whisper_lang.vm.interpreter import run_source
    assert run_source('''
fn main():
    import parallel
    import math
    let xs = parallel.map([1, 4, 9], math.sqrt, workers=2, backend="thread")
    return parallel.reduce(xs, max, 0, workers=2, backend="thread")
''') == 3.0
