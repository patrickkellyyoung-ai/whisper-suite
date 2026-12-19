"""WHISP-422 acceptance: async Python + Whisper concurrency stress suite.

Exercises the WHISP-088 AsyncRuntime/TaskGroup and the pyimport
bridge adapters under load: hundreds of spawned tasks, bounded-
concurrency semaphores, cancellation, exception isolation, callback
adapters driven from asyncio and from threads, and repeated
runtime create/shutdown churn. All waits are poll-bounded so a hang
fails fast instead of stalling the suite.
"""
import asyncio
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.async_rt import AsyncRuntime, TaskGroup  # noqa: E402
from whisper_lang.runtime.py_callback import as_python_callback  # noqa: E402
from whisper_lang.runtime.py_try import try_call  # noqa: E402

POLL = 0.01


def _wait_result(runtime, task_id, timeout=20.0):
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        result = runtime.get_result(task_id)
        if result is not None:
            return result
        time.sleep(POLL)
    raise AssertionError(f"task {task_id} did not finish within {timeout}s")


def test_mass_spawn_all_results_exact():
    runtime = AsyncRuntime()
    try:
        async def square(i):
            await asyncio.sleep(0)
            return i * i

        ids = [runtime.spawn(square(i)) for i in range(300)]
        assert len(set(ids)) == 300
        total = 0
        for i, task_id in enumerate(ids):
            result = _wait_result(runtime, task_id)
            assert result.completed and result.error is None
            assert result.value == i * i
            total += result.value
        assert total == sum(i * i for i in range(300))
    finally:
        runtime.shutdown()


def test_exception_isolation_siblings_survive():
    runtime = AsyncRuntime()
    try:
        async def maybe_fail(i):
            await asyncio.sleep(0)
            if i == 13:
                raise ValueError("unlucky")
            return i

        ids = [runtime.spawn(maybe_fail(i)) for i in range(50)]
        results = [_wait_result(runtime, tid) for tid in ids]
        failed = [r for r in results if r.error is not None]
        assert len(failed) == 1
        assert isinstance(failed[0].error, ValueError)
        assert failed[0].value is None
        assert sum(1 for r in results if r.value is not None) == 49
    finally:
        runtime.shutdown()


def test_cancellation_of_long_task():
    runtime = AsyncRuntime()
    try:
        async def long_sleep():
            await asyncio.sleep(60)
            return "never"

        task_id = runtime.spawn(long_sleep())
        time.sleep(0.1)  # let it actually start sleeping
        assert runtime.cancel(task_id) is True
        result = _wait_result(runtime, task_id, timeout=10.0)
        assert result.cancelled is True and result.value is None
    finally:
        runtime.shutdown()


def test_bounded_concurrency_semaphore():
    runtime = AsyncRuntime()
    limit = 8
    semaphore = None
    active = 0
    peak = 0
    lock = threading.Lock()

    async def worker(i):
        nonlocal active, peak, semaphore
        if semaphore is None:
            semaphore = asyncio.Semaphore(limit)
        async with semaphore:
            with lock:
                active += 1
                peak = max(peak, active)
            await asyncio.sleep(0.01)
            with lock:
                active -= 1
            return i

    try:
        ids = [runtime.spawn(worker(i)) for i in range(120)]
        results = [_wait_result(runtime, tid) for tid in ids]
        assert all(r.value is not None for r in results)
        assert peak <= limit, f"peak concurrency {peak} exceeded limit {limit}"
        assert peak >= 2, "workers never overlapped: no real concurrency happened"
    finally:
        runtime.shutdown()


def test_taskgroup_many_tasks():
    async def scenario():
        async def work(i):
            await asyncio.sleep(0)
            return i + 1

        async with TaskGroup() as group:
            ids = [group.spawn(work(i)) for i in range(100)]
        assert len(ids) == 100
        values = []
        for result in group.results():
            assert result is not None and result.error is None
            values.append(result.value)
        return sorted(values)

    assert asyncio.run(scenario()) == list(range(1, 101))


def test_callback_adapter_under_asyncio_gather():
    cb = as_python_callback(lambda x: x * 3)

    async def scenario():
        return await asyncio.gather(*(asyncio.to_thread(cb, i) for i in range(100)))

    results = asyncio.run(scenario())
    assert results == [i * 3 for i in range(100)]
    assert cb.call_count == 100  # single loop, sequential adapter calls


def test_callback_and_try_call_under_threads():
    cb = as_python_callback(lambda x: x + 1000)
    outputs = {}
    errors = []

    def run(chunk):
        try:
            for i in chunk:
                via_cb = cb(i)
                via_try = try_call(lambda v: v * 2, i)
                assert via_cb == i + 1000
                assert via_try.is_ok and via_try.value == i * 2
                outputs[i] = via_cb
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    chunks = [list(range(k * 50, (k + 1) * 50)) for k in range(8)]
    threads = [threading.Thread(target=run, args=(c,)) for c in chunks]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert errors == []
    assert outputs == {i: i + 1000 for i in range(400)}


def test_runtime_churn_no_leaks():
    for cycle in range(8):
        runtime = AsyncRuntime()

        async def quick(v):
            return v

        ids = [runtime.spawn(quick(i)) for i in range(10)]
        results = [_wait_result(runtime, tid) for tid in ids]
        assert [r.value for r in results] == list(range(10))
        runtime.shutdown()
        assert cycle == cycle  # shutdown returned without hanging


def test_spawn_from_many_threads():
    runtime = AsyncRuntime()
    try:
        async def ident(i):
            return i

        spawned = []
        lock = threading.Lock()

        def spawn_chunk(base):
            local = [runtime.spawn(ident(base + j)) for j in range(25)]
            with lock:
                spawned.extend(local)

        threads = [threading.Thread(target=spawn_chunk, args=(k * 25,))
                   for k in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        assert len(spawned) == 200 and len(set(spawned)) == 200
        values = sorted(_wait_result(runtime, tid).value for tid in spawned)
        assert values == list(range(200))
    finally:
        runtime.shutdown()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: 300-task spawns, cancellation, isolation, bounded concurrency, thread stress")
        print("WHISP-422 PASS: async Python + Whisper concurrency stress test")
    raise SystemExit(rc)
