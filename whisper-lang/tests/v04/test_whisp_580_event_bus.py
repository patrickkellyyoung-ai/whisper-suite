"""Actual cross-process publication and durable independent acknowledgements."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.stdlib.event_bus import EventBus


def test_independent_subscribers_redelivery_and_durable_ack(tmp_path):
    path = tmp_path / "bus.sqlite"
    with EventBus(path) as bus:
        a, b = bus.subscribe("a", "updates"), bus.subscribe("b", "updates")
        first = bus.publish("updates", {"number": 1})
        bus.publish("other", "ignored")
        second = bus.publish("updates", [2, "real"])
        assert [e.id for e in a.poll()] == [first, second]
        assert a.poll() == a.poll()
        a.ack(first)
        assert [e.id for e in a.poll()] == [second]
        assert [e.id for e in b.poll()] == [first, second]
    with EventBus(path) as reopened:
        a = reopened.subscribe("a", "updates", replay=True)
        assert [e.payload for e in a.poll()] == [[2, "real"]]
        a.ack(second)
        a.ack(first)
        assert a.poll() == ()


def test_real_child_process_publishes_to_parent_subscription(tmp_path):
    path = tmp_path / "process.sqlite"
    with EventBus(path) as bus:
        subscription = bus.subscribe("parent", "news")
        run = subprocess.run([sys.executable, "-m", "whisper_lang.stdlib.event_bus",
                              str(path), "news", "--publish", '{"source":"child","count":42}'],
                             cwd=ROOT, capture_output=True, text=True, check=True)
        event, = subscription.poll()
        assert event.id == int(run.stdout)
        assert event.payload == {"source": "child", "count": 42}
        subscription.ack(event.id)
        assert subscription.poll() == ()


def test_subscribe_now_replay_and_parallel_connections(tmp_path):
    path = tmp_path / "parallel.sqlite"
    with EventBus(path) as bus:
        bus.publish("work", -1)
        current = bus.subscribe("current", "work")
        history = bus.subscribe("history", "work", replay=True)
        def publish(index):
            with EventBus(path) as publisher:
                return publisher.publish("work", index)
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = list(pool.map(publish, range(20)))
        assert len(set(ids)) == 20
        assert sorted(e.payload for e in current.poll()) == list(range(20))
        assert len(history.poll()) == 21
        assert len(current.poll(limit=3)) == 3


def test_payload_ack_and_lifecycle_errors(tmp_path):
    bus = EventBus(tmp_path / "bounds.sqlite", max_payload_bytes=10)
    subscriber = bus.subscribe("test", "one")
    other = bus.publish("two", 1)
    with pytest.raises(ValueError):
        subscriber.ack(other)
    with pytest.raises(ValueError):
        subscriber.ack(12345)
    with pytest.raises(ValueError):
        bus.publish("one", float("nan"))
    with pytest.raises(ValueError):
        bus.publish("one", "x" * 20)
    with pytest.raises(ValueError):
        bus.publish("", 1)
    bus.close()
    bus.close()
    with pytest.raises(RuntimeError, match="closed"):
        subscriber.poll()


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-580 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
