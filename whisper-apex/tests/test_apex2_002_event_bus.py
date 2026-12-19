import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"C:\Users\Kelly\Desktop\Projects\whisper_apex")))
from apex.personas_v2.event_bus import GossipEventBus


def test_gossip_event_bus_pubsub_and_sync():
    bus = GossipEventBus(max_history=50)
    received_nova = []
    received_rex = []

    bus.subscribe("nova", "world.*", lambda e: received_nova.append(e))
    bus.subscribe("rex", "*", lambda e: received_rex.append(e))

    # Nova publishes; Nova should not receive her own event, Rex should
    ev1 = bus.publish("world.weather", "nova", {"state": "rain"})
    assert len(received_nova) == 0
    assert len(received_rex) == 1
    assert received_rex[0].payload["state"] == "rain"

    # Unsubscribed persona 'lyra' can pull via gossip_sync
    synced = bus.gossip_sync("lyra", topic_filter="world.*")
    assert len(synced) == 1
    assert synced[0].id == ev1.id

    # Idempotent gossip_sync
    assert bus.gossip_sync("lyra", topic_filter="world.*") == []
    assert bus.stats()["published"] == 1
