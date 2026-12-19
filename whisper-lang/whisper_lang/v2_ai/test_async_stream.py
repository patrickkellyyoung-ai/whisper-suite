"""Exercise Whisper stream cancellation and backpressure with real asyncio tasks."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend.unified_parser import parse_module
from whisper_lang.v2_ai.async_stream import AsyncStream, run_for_await


_SOURCE = "async fn consume(s: stream<str>) { for await token in s { use(token) } }"


def _loop():
    return parse_module(_SOURCE).items[0].body.body[0]


def test_slow_consumer_prevents_producer_prefetch_until_released():
    async def verify():
        entered = asyncio.Event()
        release = asyncio.Event()
        pulls, handled = [], []

        async def producer():
            for value in ("one", "two", "three"):
                pulls.append(value)
                yield value

        async def body(block, name, value):
            if value == "one":
                entered.set()
                await release.wait()
            handled.append(value)
            return True

        task = asyncio.create_task(run_for_await(_loop(), {"s": AsyncStream(producer(), str)}, body))
        await asyncio.wait_for(entered.wait(), 3)
        # Give any incorrectly scheduled prefetch tasks a turn before inspecting.
        await asyncio.sleep(0)
        assert pulls == ["one"] and handled == [] and not task.done()
        release.set()
        await asyncio.wait_for(task, 3)
        assert pulls == handled == ["one", "two", "three"]

    asyncio.run(verify())


@pytest.mark.parametrize("cancel_when", ["producer_waits", "consumer_waits"])
def test_cancellation_propagates_and_closes_without_extra_reads(cancel_when):
    async def verify():
        blocked = asyncio.Event()
        never = asyncio.Event()
        events = []

        async def producer():
            try:
                events.append("pull")
                if cancel_when == "producer_waits":
                    blocked.set()
                    await never.wait()
                yield "one"
                events.append("unexpected second pull")
                yield "two"
            finally:
                events.append("close")

        async def body(block, name, value):
            events.append(f"consume {value}")
            blocked.set()
            await never.wait()
            return True

        stream = AsyncStream(producer(), str)
        task = asyncio.create_task(run_for_await(_loop(), {"s": stream}, body))
        await asyncio.wait_for(blocked.wait(), 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 3)
        assert task.cancelled()
        expected = ["pull", "consume one", "close"] if cancel_when == "consumer_waits" else ["pull", "close"]
        assert events == expected
        with pytest.raises(StopAsyncIteration):
            await anext(stream)

    asyncio.run(verify())


def test_consumer_error_propagates_after_producer_cleanup():
    async def verify():
        closed = asyncio.Event()

        async def producer():
            try:
                yield "one"
                pytest.fail("The consumer's failure must prevent a second pull")
            finally:
                closed.set()

        async def body(block, name, value):
            raise RuntimeError(f"consumer rejected {value}")

        with pytest.raises(RuntimeError, match="consumer rejected one"):
            await run_for_await(_loop(), {"s": AsyncStream(producer(), str)}, body)
        assert closed.is_set()

    asyncio.run(verify())


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-030-R2 ASYNC STREAM REGRESSIONS PASSED")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
