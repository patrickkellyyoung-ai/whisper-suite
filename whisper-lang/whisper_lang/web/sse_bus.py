import asyncio
from typing import Dict, Any

class SSEBus:
    def __init__(self):
        self.subscribers: Dict[str, asyncio.Queue] = {}

    async def subscribe(self, client_id: str) -> asyncio.Queue:
        """Registers a new client and returns their message queue."""
        queue = asyncio.Queue()
        self.subscribers[client_id] = queue
        return queue

    async def publish(self, event_type: str, data: Dict[str, Any]):
        """Broadcasts an event to all active subscribers."""
        message = {
            "event": event_type,
            "data": data
        }
        if not self.subscribers:
            return
            
        for queue in self.subscribers.values():
            await queue.put(message)

    async def unsubscribe(self, client_id: str):
        """Removes a client from the bus."""
        if client_id in self.subscribers:
            del self.subscribers[client_id]

    def get_active_count(self) -> int:
        return len(self.subscribers)

async def test_sse_bus():
    bus = SSEBus()
    client_id = "test_client_1"
    
    # Test Subscribe
    queue = await bus.subscribe(client_id)
    assert bus.get_active_count() == 1
    
    # Test Publish
    test_data = {"msg": "hello world"}
    await bus.publish("test_event", test_data)
    
    received = await queue.get()
    assert received["event"] == "test_event"
    assert received["data"] == test_data
    
    # Test Unsubscribe
    await bus.unsubscribe(client_id)
    assert bus.get_active_count() == 0
    print("SSE_BUS_OK")

if __name__ == "__main__":
    asyncio.run(test_sse_bus())
