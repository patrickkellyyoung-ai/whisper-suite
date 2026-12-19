"""WHISP-685: bounded concurrency, deadlock, and cancellation stress suite."""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from operator import add
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.async_v2 import TaskGroup, gather, run_async, with_timeout
from whisper_lang.vm.channels_v2 import Channel, ChannelClosedError
from whisper_lang.vm.parallel_for import ParallelForError, parallel_for, parallel_reduce

PASS_TOKEN = "WHISP-685 PASS"


def _square(value: int) -> int:
    return value * value


def _sleep_index(value: int) -> tuple[int, int]:
    time.sleep((value % 5) * 0.001)
    return os.getpid(), value


def _fail_at(value: int) -> int:
    if value == 37:
        raise ValueError("stress sentinel")
    return value


async def _channel_stress_round(round_id: int) -> tuple[int, int, int]:
    channel = Channel(capacity=3)
    produced = 120
    consumed: list[tuple[int, int]] = []

    async def producer(pid: int) -> None:
        for i in range(40):
            await channel.send((pid, round_id * 1000 + i))
            if i % 7 == 0:
                await asyncio.sleep(0)

    async def consumer() -> None:
        for _ in range(produced):
            consumed.append(await channel.recv())

    async with asyncio.timeout(2.0):
        await asyncio.gather(consumer(), *(producer(p) for p in range(3)))
    assert len(consumed) == produced
    assert len(set(consumed)) == produced
    assert {pid for pid, _ in consumed} == {0, 1, 2}
    channel.close()
    assert channel.is_closed
    try:
        await channel.send((9, 9))
    except ChannelClosedError:
        pass
    else:
        raise AssertionError("closed channel accepted a send")
    return len(consumed), len(set(consumed)), sum(value for _, value in consumed)


async def _structured_cancellation() -> bool:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def child() -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    try:
        async with TaskGroup() as group:
            group.spawn(child())
            await asyncio.wait_for(started.wait(), timeout=1)
            raise RuntimeError("cancel parent")
    except RuntimeError as error:
        assert str(error) == "cancel parent"
    assert cancelled.is_set(), "TaskGroup failed to cancel blocked child"
    return True


def test_bounded_channel_producers_consumers_no_deadlock() -> None:
    async def scenario() -> list[tuple[int, int, int]]:
        return await asyncio.gather(*(_channel_stress_round(i) for i in range(8)))

    results = run_async(scenario)
    assert all(sent == unique == 120 for sent, unique, _ in results)
    assert sum(total for _, _, total in results) > 0


def test_structured_tasks_cancellation_and_timeout() -> None:
    assert run_async(_structured_cancellation)
    cancelled = False

    async def slow() -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def scenario() -> None:
        try:
            await with_timeout(slow(), 0.02)
        except asyncio.TimeoutError:
            return
        raise AssertionError("timeout did not fire")

    run_async(scenario)
    assert cancelled


def test_parallel_thread_process_parity_and_exception_propagation() -> None:
    values = list(range(250))
    expected = [_square(value) for value in values]
    assert parallel_for(values, _square, workers=1, backend="sequential") == expected
    assert parallel_for(values, _square, workers=6, backend="thread", chunksize=3) == expected
    process_available = True
    try:
        process_result = parallel_for(values, _square, workers=4, backend="process", chunksize=5)
    except PermissionError:
        process_available = False
        process_result = []
    if process_available:
        assert process_result == expected
    pairs = parallel_for(values, _sleep_index, workers=5, backend="thread", ordered=False)
    assert sorted(index for index, (_pid, value) in pairs if value == values[index]) == list(range(250))
    try:
        parallel_for(range(100), _fail_at, workers=4, backend="thread", chunksize=1)
    except ParallelForError as error:
        assert error.index == 37 and "stress sentinel" in error.original
    else:
        raise AssertionError("worker failure was swallowed")
    try:
        process_total = parallel_reduce(values, _square, add, 0, workers=4, backend="process")
    except PermissionError:
        process_total = None
    if process_available:
        assert process_total == sum(expected)


def test_repeated_runner_rounds_under_wall_clock_guard() -> None:
    start = time.monotonic()
    for round_id in range(20):
        result = run_async(_channel_stress_round, round_id)
        assert result[:2] == (120, 120)
    assert time.monotonic() - start < 8.0


def main() -> int:
    test_bounded_channel_producers_consumers_no_deadlock()
    test_structured_tasks_cancellation_and_timeout()
    test_parallel_thread_process_parity_and_exception_propagation()
    test_repeated_runner_rounds_under_wall_clock_guard()
    print(f"{PASS_TOKEN}: bounded channels, task cancellation, parallel parity and 28 stress rounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
