"""WHISP-493: WebSocket bi-directional bridge for low-latency `web` widgets."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict


class WidgetWsBridge:
    """Routes incoming JSON widget events to registered handlers and encodes replies."""

    def __init__(self) -> None:
        self._handlers: Dict[str, Callable[[Dict[str, Any]], Any]] = {}

    def on(self, event_type: str, handler: Callable[[Dict[str, Any]], Any]) -> None:
        self._handlers[event_type] = handler

    def handle_frame(self, raw_json: str) -> str:
        msg = json.loads(raw_json)
        event_type = msg.get("type", "")
        payload = msg.get("payload", {})
        if event_type not in self._handlers:
            return json.dumps({"ok": False, "error": f"Unknown event: {event_type}"})
        result = self._handlers[event_type](payload)
        return json.dumps({"ok": True, "type": event_type, "result": result})
