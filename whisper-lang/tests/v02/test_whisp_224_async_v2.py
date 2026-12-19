"""WHISP-224: Tests for structured `async` / `await` task groups & cancellation."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.async_v2 import TaskGroup, gather, run_async, with_timeout


def test_task_group_and_gather() -> None:
    async def work(n: int) -> int:
        await asyncio.sleep(0.01)
        return n * 2

    async def scenario() -> list[int]:
        async with TaskGroup() as tg:
            t1 = tg.spawn(work(3))
            t2 = tg.spawn(work(4))
        return await gather(t1, t2)

    assert run_async(scenario) == [6, 8]


def test_timeout_cancellation() -> None:
    cancelled = False

    async def slow() -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(5.0)
        except asyncio.CancelledError:
            cancelled = True
            raise

    async def scenario() -> None:
        try:
            await with_timeout(slow(), 0.02)
            raise AssertionError("expected TimeoutError")
        except asyncio.TimeoutError:
            pass

    run_async(scenario)
    assert cancelled is True


def main() -> int:
    test_task_group_and_gather()
    test_timeout_cancellation()
    print("WHISP-224 PASS: structured async TaskGroup, gather & timeout cancellation verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
