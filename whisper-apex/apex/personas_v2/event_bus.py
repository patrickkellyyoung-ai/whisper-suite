from collections import deque
from dataclasses import dataclass, field
import fnmatch
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set
import uuid


@dataclass
class PersonaEvent:
    topic: str
    sender: str
    payload: Dict[str, Any]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timestamp: float = field(default_factory=time.time)
    ttl_hops: int = 3
    seen_by: Set[str] = field(default_factory=set)


class GossipEventBus:
    """Thread-safe shared world/workspace event gossip bus across personas."""

    def __init__(self, max_history: int = 1000):
        self._lock = threading.RLock()
        self._subscriptions: Dict[str, Dict[str, List[Callable[[PersonaEvent], None]]]] = {}
        self._history: deque[PersonaEvent] = deque(maxlen=max_history)
        self._published_count = 0
        self._delivered_count = 0

    def subscribe(self, persona_id: str, topic_pattern: str, handler: Callable[[PersonaEvent], None]) -> None:
        if not persona_id or not topic_pattern or not callable(handler):
            raise ValueError("persona_id, topic_pattern, and callable handler are required")
        with self._lock:
            persona_subs = self._subscriptions.setdefault(persona_id, {})
            handlers = persona_subs.setdefault(topic_pattern, [])
            if handler not in handlers:
                handlers.append(handler)

    def unsubscribe(self, persona_id: str, topic_pattern: Optional[str] = None) -> None:
        with self._lock:
            if persona_id not in self._subscriptions:
                return
            if topic_pattern is None:
                del self._subscriptions[persona_id]
            else:
                self._subscriptions[persona_id].pop(topic_pattern, None)

    def publish(self, topic: str, sender: str, payload: Optional[Dict[str, Any]] = None, ttl_hops: int = 3) -> PersonaEvent:
        if not topic or not sender:
            raise ValueError("topic and sender are required")
        event = PersonaEvent(
            topic=topic,
            sender=sender,
            payload=dict(payload or {}),
            ttl_hops=max(1, int(ttl_hops)),
            seen_by={sender},
        )
        callbacks: List[Callable[[PersonaEvent], None]] = []
        with self._lock:
            self._history.append(event)
            self._published_count += 1
            for persona_id, patterns in self._subscriptions.items():
                if persona_id == sender:
                    continue
                for pattern, handlers in patterns.items():
                    if fnmatch.fnmatchcase(topic, pattern):
                        event.seen_by.add(persona_id)
                        callbacks.extend(handlers)

        for cb in callbacks:
            cb(event)
            with self._lock:
                self._delivered_count += 1
        return event

    def gossip_sync(self, persona_id: str, topic_filter: Optional[str] = None) -> List[PersonaEvent]:
        """Pull unseen events from the shared bus for a persona."""
        delivered: List[PersonaEvent] = []
        with self._lock:
            for event in self._history:
                if persona_id in event.seen_by:
                    continue
                if len(event.seen_by) > event.ttl_hops + 1:
                    continue
                if topic_filter and not fnmatch.fnmatchcase(event.topic, topic_filter):
                    continue
                event.seen_by.add(persona_id)
                delivered.append(event)
                self._delivered_count += 1
        return delivered

    def get_history(self, topic_pattern: Optional[str] = None, limit: int = 50) -> List[PersonaEvent]:
        with self._lock:
            items = list(self._history)
        if topic_pattern:
            items = [e for e in items if fnmatch.fnmatchcase(e.topic, topic_pattern)]
        return items[-max(0, limit):]

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "subscribers": len(self._subscriptions),
                "history_size": len(self._history),
                "published": self._published_count,
                "delivered": self._delivered_count,
            }
