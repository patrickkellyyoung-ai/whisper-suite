import asyncio
import pytest

class ChannelClosedError(Exception):
    """Raised when attempting to send to a closed channel."""
    pass

class Channel:
    def __init__(self, capacity: int):
        self._capacity = capacity
        self._queue = asyncio.Queue(maxsize=capacity)
        self._closed = False

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def is_empty(self) -> bool:
        return self._queue.empty()

    async def send(self, item):
        if self._closed:
            raise ChannelClosedError("Cannot send to a closed channel")
        await self._queue.put(item)

    async def recv(self):
        return await self._queue.get()

    def close(self):
        self._closed = True

    async def drain_recv(self):
        """Helper to get item if available, else None if empty and closed."""
        if self._queue.empty() and self._closed:
            return None
        return await self.recv()

async def test_normal_send_recv():
    ch = Channel(2)
    await ch.send(1)
    await ch.send(2)
    assert await ch.recv() == 1
    assert await ch.recv() == 2

async def test_capacity_limits():
    ch = Channel(1)
    await ch.send("first")
    
    async def delayed_recv():
        await asyncio.sleep(0.1)
        return await ch.recv()

    task = asyncio.create_task(delayed_version := delayed_recv())
    
    # This should block until delayed_recv runs
    await ch.send("second")
    res = await task
    assert res == "first"
    assert await ch.recv() == "second"

async def test_closing_semantics():
    ch = Channel(5)
    await ch.send(1)
    await ch.send(2)
    ch.close()
    
    assert ch.is_closed is True
    
    with pytest.raises(ChannelClosedError):
        await ch.send(3)
        
    assert await ch.recv() == 1
    assert await ch.recv() == 2
    assert ch.is_empty is True

async def test_multi_producer_consumer():
    ch = Channel(2)
    
    async def producer(n):
        for i in range(n):
            await ch.send(i)

    async def consumer(n, results):
        for _ in range(n):
            val = await ch.recv()
            results.append(val)

    results = []
    await asyncio.gather(
        producer(5),
        producer(5),
        consumer(10, results)
    )
    
    assert len(results) == 10

async def run_tests():
    # Manual test execution to avoid dependency on pytest runner for the OK token
    try:
        await test_normal_send_recv()
        await test_capacity_limits()
        await test_closing_semantics()
        await test_multi_producer_consumer()
        print("CHANNELS_V2_OK")
    except Exception as e:
        print(f"Tests failed: {e}")
        raise e

if __name__ == "__main__":
    asyncio.run(run_tests())
