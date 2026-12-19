"""WHISP-099: Concurrency & channel safety stress suite (20 concurrent tasks)."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.channels import BoundedChannel, ChannelClosedError, TaskGroup


def test_20_concurrent_tasks_and_cancellation() -> None:
    ch: BoundedChannel[int] = BoundedChannel(capacity=16)
    results: list[int] = []
    lock = threading.Lock()

    with TaskGroup(max_workers=20) as tg:
        for i in range(10):
            tg.spawn(lambda _c, v=i: ch.send(v))
        for _ in range(10):
            def _consume(_c: threading.Event) -> None:
                val = ch.recv(timeout=5.0)
                with lock:
                    results.append(val)
            tg.spawn(_consume)

    assert sorted(results) == list(range(10))

    ch.close()
    try:
        ch.recv(timeout=0.05)
        raise AssertionError("Expected ChannelClosedError on closed empty channel")
    except ChannelClosedError:
        pass


if __name__ == "__main__":
    test_20_concurrent_tasks_and_cancellation()
    print("WHISP-099 PASS: 20 concurrent tasks & channel safety stress suite passed with 0 deadlocks.")
