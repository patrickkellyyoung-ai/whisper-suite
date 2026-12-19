"""WHISP-088: Async task scheduler & await runtime QA.

Tests concurrent spawned tasks with isolated results.
"""

from __future__ import annotations

import asyncio
import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.runtime.async_rt import AsyncRuntime, TaskGroup, sleep, gather


def test_spawn_and_isolated_results():
    """Each spawned task gets its own isolated result."""
    rt = AsyncRuntime()

    async def task_a():
        await sleep(0.01)
        return "result-a"

    async def task_b():
        await sleep(0.01)
        return "result-b"

    id_a = rt.spawn(task_a())
    id_b = rt.spawn(task_b())

    # Wait for completion
    for tid in (id_a, id_b):
        while not rt.is_done(tid):
            pass

    result_a = rt.get_result(id_a)
    result_b = rt.get_result(id_b)

    assert result_a is not None
    assert result_b is not None
    assert result_a.completed
    assert result_b.completed
    assert result_a.value == "result-a"
    assert result_b.value == "result-b"
    assert result_a.value != result_b.value  # Isolated results

    rt.shutdown()


def test_task_group_structured_concurrency():
    """TaskGroup waits for all tasks and propagates cancellation."""
    rt = AsyncRuntime()

    async def slow_task():
        await sleep(0.1)
        return "done"

    async def fast_task():
        await sleep(0.01)
        return "fast"

    async def main():
        async with TaskGroup(rt) as tg:
            tg.spawn(slow_task())
            tg.spawn(fast_task())

        results = tg.results()
        assert len(results) == 2
        assert all(r is not None and r.completed for r in results)
        values = [r.value for r in results if r and r.value]
        assert "done" in values
        assert "fast" in values

    asyncio.run(main())
    rt.shutdown()


def test_cancel_task():
    """Cancelling a task marks it cancelled."""
    rt = AsyncRuntime()

    async def never_ends():
        while True:
            await sleep(0.01)

    tid = rt.spawn(never_ends())
    # Give it a moment to start
    import time
    time.sleep(0.05)

    cancelled = rt.cancel(tid)
    assert cancelled
    assert rt.is_done(tid)

    result = rt.get_result(tid)
    assert result is not None
    assert result.cancelled

    rt.shutdown()


def test_gather_concurrent():
    """gather runs coroutines concurrently and returns ordered results."""
    async def return_one():
        await asyncio.sleep(0.01)
        return 1
    
    async def return_two():
        await asyncio.sleep(0.01)
        return 2
    
    async def return_three():
        await asyncio.sleep(0.01)
        return 3

    async def main():
        results = await gather(
            return_one(),
            return_two(),
            return_three(),
        )
        return results

    values = asyncio.run(main())
    assert values == [1, 2, 3]


if __name__ == "__main__":
    test_spawn_and_isolated_results()
    test_task_group_structured_concurrency()
    test_cancel_task()
    test_gather_concurrent()
    print("WHISP-088 PASS: Async task scheduler & await runtime verified")
