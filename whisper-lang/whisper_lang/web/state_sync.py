"""WHISP-474: Reactive session state (`web.state`) with live DOM diff/SSE updates."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List


class ReactiveSessionState:
    """Tracks per-session state and emits SSE DOM-diff patches on mutation."""

    def __init__(self, initial: Dict[str, Any] | None = None) -> None:
        self._state: Dict[str, Any] = dict(initial or {})
        self._subscribers: List[Callable[[str], None]] = []

    def get(self, key: str, default: Any = None) -> Any:
        return self._state.get(key, default)

    def set(self, key: str, value: Any) -> str:
        old = self._state.get(key)
        self._state[key] = value
        patch = {"op": "replace" if old is not None else "add", "key": key, "value": value}
        sse_frame = f"event: dom-diff\ndata: {json.dumps(patch)}\n\n"
        for sub in self._subscribers:
            sub(sse_frame)
        return sse_frame

    def subscribe(self, callback: Callable[[str], None]) -> None:
        self._subscribers.append(callback)

    def snapshot(self) -> Dict[str, Any]:
        return dict(self._state)
