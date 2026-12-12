"""Actual threaded delivery and shared-contract message filtering (APEX-086)."""
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ChatMessage
from apex.planning.comm_history import CommunicationJournal
from apex.planning.message_bus import MessageBus, MessageBusError


def test_recipient_task_sender_filters_preserve_other_messages_and_order():
    bus = MessageBus()
    first = bus.send(ChatMessage("assistant", "a"), sender="Worker", recipient="Planner", task_id="one")
    second = bus.send(ChatMessage("assistant", "b"), sender="Reviewer", recipient="Planner", task_id="two")
    third = bus.send(ChatMessage("assistant", "c"), sender="Worker", recipient="Coder", task_id="one")
    assert bus.receive("Planner", task_id="two", sender="Reviewer") == second
    assert bus.receive("Planner", task_id="two") is None
    assert bus.pending() == (first, third)
    assert bus.receive("Coder") == third
    assert bus.receive("Planner", sender="Worker") == first
    assert bus.pending() == ()
    assert first.timestamp.endswith("Z") and first.task_id == "one"


def test_typed_payload_snapshot_survives_producer_and_consumer_mutation():
    bus = MessageBus()
    message = ChatMessage("assistant", "tool result", name="Worker", tool_call_id="call",
                          tool_calls=[{"id": "call", "arguments": {"paths": ["a.py"]}}])
    expected = asdict(message)
    envelope = bus.send(message, sender="Worker", recipient="Planner", task_id="task")
    message.tool_calls[0]["arguments"]["paths"].append("changed.py")
    message.content = "changed"
    received = bus.receive("Planner")
    assert received == envelope and asdict(received.message) == expected
    received.message.tool_calls.clear()
    assert asdict(received.message) == expected


def test_real_concurrent_workers_deliver_each_message_once():
    bus = MessageBus(max_pending=256)

    def producer(name, recipient):
        return [bus.send(ChatMessage("assistant", str(index)), sender=name,
                         recipient=recipient, task_id="task") for index in range(100)]

    def consumer(recipient):
        return [bus.receive(recipient, task_id="task", timeout=5) for _ in range(100)]

    with ThreadPoolExecutor(max_workers=4) as pool:
        a = pool.submit(consumer, "Planner")
        b = pool.submit(consumer, "Reviewer")
        x = pool.submit(producer, "Coder", "Planner")
        y = pool.submit(producer, "Researcher", "Reviewer")
        sent_a, sent_b = x.result(10), y.result(10)
        got_a, got_b = a.result(10), b.result(10)
    assert got_a == sent_a and got_b == sent_b
    assert len({item.id for item in got_a + got_b}) == 200
    assert [item.message.content for item in got_a] == [str(i) for i in range(100)]
    assert bus.pending() == ()


def test_backpressure_does_not_deliver_or_journal_rejected_message(tmp_path):
    with CommunicationJournal(tmp_path / "journal.db") as journal:
        bus = MessageBus(max_pending=1, journal=journal)
        first = bus.send(ChatMessage("assistant", "accepted"), sender="Coder",
                         recipient="Planner", task_id="task")
        with pytest.raises(MessageBusError) as error:
            bus.send(ChatMessage("assistant", "rejected"), sender="Coder",
                     recipient="Planner", task_id="task")
        assert error.value.code == "BACKPRESSURE"
        assert len(journal.timeline("task")) == 1
        assert bus.receive("Planner") == first
        bus.send(ChatMessage("assistant", "capacity recovered"), sender="Coder",
                 recipient="Planner", task_id="task")
        assert len(journal.timeline("task")) == 2


def test_optional_journal_preserves_shared_message_and_restarts(tmp_path):
    path = tmp_path / "journal.db"
    with CommunicationJournal(path) as journal:
        bus = MessageBus(journal=journal)
        message = ChatMessage("tool", "42", tool_call_id="tool-1")
        sent = bus.send(message, sender="Coder", recipient="Planner", task_id="task")
        assert bus.receive("Planner") == sent
    with CommunicationJournal(path) as journal:
        events = journal.timeline("task")
        assert len(events) == 1 and events[0].payload["tool_call_id"] == "tool-1"
        assert events[0].agent_id == "Coder" and events[0].recipient == "Planner"


def test_close_wakes_blocked_receivers_and_allows_queued_drain():
    bus = MessageBus()
    entered, exited = threading.Event(), threading.Event()
    errors = []

    def wait():
        entered.set()
        try:
            bus.receive("Planner", timeout=None)
        except MessageBusError as error:
            errors.append(error.code)
        finally:
            exited.set()

    thread = threading.Thread(target=wait)
    thread.start()
    try:
        assert entered.wait(2)
        bus.close()
        assert exited.wait(2)
    finally:
        bus.close()
        thread.join(2)
    assert errors == ["BUS_CLOSED"] and not thread.is_alive()
    bus = MessageBus()
    sent = bus.send(ChatMessage("assistant", "queued"), sender="Coder", recipient="Planner", task_id="task")
    bus.close()
    assert bus.receive("Planner") == sent
    with pytest.raises(MessageBusError, match="closed"):
        bus.receive("Planner")


def test_invalid_contract_and_filters_fail_explicitly():
    bus = MessageBus()
    for timeout in (-1, float("nan"), float("inf"), True):
        with pytest.raises(MessageBusError) as error:
            bus.receive("Planner", timeout=timeout)
        assert error.value.code == "INVALID_INPUT"
    with pytest.raises(MessageBusError, match="ChatMessage"):
        bus.send({"role": "assistant"}, sender="Coder", recipient="Planner", task_id="task")
    with pytest.raises(MessageBusError, match="task_id"):
        bus.send(ChatMessage("assistant", "text"), sender="Coder", recipient="Planner", task_id="")
    bus.close()
    with pytest.raises(MessageBusError, match="closed"):
        bus.send(ChatMessage("assistant", "text"), sender="Coder", recipient="Planner", task_id="task")


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("APEX_086_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
