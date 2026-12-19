"""WHISP-089: Test typed bounded Channels & structured TaskGroups."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.channels import BoundedChannel, ChannelClosedError, TaskGroup


def test_channels_and_taskgroup() -> None:
    ch: BoundedChannel[int] = BoundedChannel(capacity=4)
    received: list[int] = []

    with TaskGroup(max_workers=2) as tg:
        tg.spawn(lambda _c: [ch.send(i) for i in range(5)])
        tg.spawn(lambda _c: [received.append(ch.recv()) for _ in range(5)])

    assert received == [0, 1, 2, 3, 4]
    ch.close()
    try:
        ch.send(99)
        raise AssertionError("Expected ChannelClosedError")
    except ChannelClosedError:
        pass

    # Cancellation propagation
    saw_cancel = threading.Event()
    with TaskGroup(max_workers=2) as tg2:
        tg2.spawn(lambda c: c.wait(timeout=2.0) and saw_cancel.set())
        tg2.cancel()
    assert saw_cancel.is_set()


if __name__ == "__main__":
    test_channels_and_taskgroup()
    print("WHISP-089 PASS: BoundedChannel producer/consumer & TaskGroup cancellation verified.")
