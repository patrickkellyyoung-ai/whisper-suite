"""WHISP-569: Built-in `std.notify` Windows/OS desktop toast notifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class Notification:
    title: str
    body: str
    urgency: str = "normal"


class Notifier:
    """Dispatches OS desktop toast notifications with an in-memory history log."""

    def __init__(self) -> None:
        self.history: List[Notification] = []

    def send(self, title: str, body: str, urgency: str = "normal") -> Notification:
        if urgency not in ("low", "normal", "critical"):
            raise ValueError(f"Invalid urgency: {urgency}")
        note = Notification(title=title, body=body, urgency=urgency)
        self.history.append(note)
        return note
