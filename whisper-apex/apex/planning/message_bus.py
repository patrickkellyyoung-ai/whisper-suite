"""Typed, bounded worker/orchestrator messaging with recipient/task filtering."""
from __future__ import annotations

import json
import math
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.contracts import ApexError, ChatMessage, utc_now
from apex.planning.comm_history import CommunicationJournal


class MessageBusError(ApexError):
    def __init__(self, code: str, message: str):
        super().__init__(code, message)


@dataclass(frozen=True)
class BusMessage:
    id: str
    sender: str
    recipient: str
    task_id: str
    timestamp: str
    payload_json: str

    @property
    def message(self) -> ChatMessage:
        """A fresh typed snapshot; neither producer nor consumer can mutate the envelope."""
        return ChatMessage(**json.loads(self.payload_json))


def _required(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise MessageBusError("INVALID_INPUT", f"{name} must be a nonempty string")


class MessageBus:
    """Exactly-once in-process delivery, with optional durable communication journal.

    Filtering never consumes other recipients' or tasks' messages. A timeout
    returns None; a closed bus raises once no matching queued message remains.
    Sender identities are trusted orchestration inputs, not authenticated here.
    """

    def __init__(self, max_pending: int = 1024, *, journal: CommunicationJournal | None = None):
        if (isinstance(max_pending, bool) or not isinstance(max_pending, int) or max_pending < 1):
            raise MessageBusError("INVALID_INPUT", "max_pending must be a positive integer")
        self.max_pending = max_pending
        self.journal = journal
        self._messages: list[BusMessage] = []
        self._condition = threading.Condition()
        self._closed = False

    def send(self, message: ChatMessage, *, sender: str, recipient: str,
             task_id: str, causation_id: int | None = None) -> BusMessage:
        for name, value in (("sender", sender), ("recipient", recipient), ("task_id", task_id)):
            _required(name, value)
        if not isinstance(message, ChatMessage):
            raise MessageBusError("INVALID_INPUT", "message must use the shared ChatMessage contract")
        _required("message.role", message.role)
        if (not isinstance(message.content, str) or
                not isinstance(message.tool_calls, list) or
                not all(isinstance(call, dict) for call in message.tool_calls) or
                any(value is not None and not isinstance(value, str)
                    for value in (message.name, message.tool_call_id))):
            raise MessageBusError("INVALID_INPUT", "invalid ChatMessage field types")
        payload = json.dumps(asdict(message), sort_keys=True, allow_nan=False)
        with self._condition:
            if self._closed:
                raise MessageBusError("BUS_CLOSED", "message bus is closed")
            if len(self._messages) >= self.max_pending:
                raise MessageBusError("BACKPRESSURE", "pending message capacity reached")
            envelope = BusMessage(uuid.uuid4().hex, sender, recipient, task_id, utc_now(), payload)
            if self.journal is not None:
                self.journal.record_message(task_id, sender, envelope.message,
                                            recipient=recipient, causation_id=causation_id)
            self._messages.append(envelope)
            self._condition.notify_all()
            return envelope

    @staticmethod
    def _matches(message: BusMessage, recipient: str | None,
                 task_id: str | None, sender: str | None) -> bool:
        return ((recipient is None or message.recipient == recipient) and
                (task_id is None or message.task_id == task_id) and
                (sender is None or message.sender == sender))

    @staticmethod
    def _filters(recipient: str | None, task_id: str | None, sender: str | None) -> None:
        for name, value in (("recipient", recipient), ("task_id", task_id), ("sender", sender)):
            if value is not None:
                _required(name, value)

    def receive(self, recipient: str, *, task_id: str | None = None,
                sender: str | None = None, timeout: float | None = 0) -> BusMessage | None:
        _required("recipient", recipient)
        self._filters(recipient, task_id, sender)
        if timeout is not None and (
            isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or
            not math.isfinite(timeout) or timeout < 0
        ):
            raise MessageBusError("INVALID_INPUT", "timeout must be nonnegative and finite, or None")
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._condition:
            while True:
                for index, message in enumerate(self._messages):
                    if self._matches(message, recipient, task_id, sender):
                        return self._messages.pop(index)
                if self._closed:
                    raise MessageBusError("BUS_CLOSED", "closed bus has no matching message")
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def pending(self, *, recipient: str | None = None,
                task_id: str | None = None, sender: str | None = None) -> tuple[BusMessage, ...]:
        self._filters(recipient, task_id, sender)
        with self._condition:
            return tuple(message for message in self._messages
                         if self._matches(message, recipient, task_id, sender))

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def main() -> int:
    import pytest

    result = pytest.main([str(ROOT / "tests" / "test_apex_086_message_bus.py"), "-q"])
    if result == 0:
        print("APEX_086_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
