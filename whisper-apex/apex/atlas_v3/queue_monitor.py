"""Batch-queue depth and active-slot monitor for the shared ATLAS server (APEX2-076).

Reads the server's slot table (one entry per decoding slot, each with
``id``, ``is_processing`` and ``n_ctx``) plus the pending request count, and
derives: active slots, idle slots, occupancy, queue depth, and a rough wait
estimate. ``QueueMonitor`` keeps a bounded history and raises an alert when
the queue stays deeper than a threshold for several consecutive polls, so a
single burst does not page anyone.

Input is a decoded JSON payload; fetching it is the caller's job.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Mapping, Sequence


class QueueStatusError(ValueError):
    """Raised when a slot or queue payload is malformed."""


@dataclass(frozen=True)
class QueueSnapshot:
    timestamp: float
    total_slots: int
    active_slots: int
    idle_slots: int
    queue_depth: int
    occupancy_pct: float
    est_wait_s: float | None  # None when there is nothing to estimate from


def parse_slots(slots: Any) -> tuple[int, int]:
    """Return (total, active) from a slot list. Raises on malformed entries."""
    if not isinstance(slots, Sequence) or isinstance(slots, (str, bytes)):
        raise QueueStatusError("slots must be a list")
    seen_ids: set[int] = set()
    active = 0
    for slot in slots:
        if not isinstance(slot, Mapping):
            raise QueueStatusError("each slot must be an object")
        sid = slot.get("id")
        if isinstance(sid, bool) or not isinstance(sid, int):
            raise QueueStatusError("slot id must be an integer")
        if sid in seen_ids:
            raise QueueStatusError(f"duplicate slot id {sid}")
        seen_ids.add(sid)
        processing = slot.get("is_processing")
        if not isinstance(processing, bool):
            raise QueueStatusError(f"slot {sid} is_processing must be a boolean")
        if processing:
            active += 1
    return len(slots), active


def build_snapshot(payload: Mapping[str, Any], timestamp: float,
                   avg_request_s: float | None = None) -> QueueSnapshot:
    """Derive a snapshot from ``{"slots": [...], "queue": N}``.

    ``avg_request_s`` is the recent mean service time. When supplied, the wait
    estimate is ``queue_depth * avg_request_s / total_slots``.
    """
    if not isinstance(payload, Mapping):
        raise QueueStatusError("status payload must be an object")
    total, active = parse_slots(payload.get("slots"))
    queue = payload.get("queue", 0)
    if isinstance(queue, bool) or not isinstance(queue, int) or queue < 0:
        raise QueueStatusError("queue must be a non-negative integer")
    if total == 0:
        raise QueueStatusError("server reports zero slots")
    if avg_request_s is not None and avg_request_s < 0:
        raise ValueError("avg_request_s must be non-negative")
    occupancy = 100.0 * active / total
    wait = None
    if avg_request_s is not None and queue > 0:
        wait = queue * avg_request_s / total
    return QueueSnapshot(
        timestamp=timestamp,
        total_slots=total,
        active_slots=active,
        idle_slots=total - active,
        queue_depth=queue,
        occupancy_pct=occupancy,
        est_wait_s=wait,
    )


@dataclass(frozen=True)
class Alert:
    kind: str
    message: str
    timestamp: float


class QueueMonitor:
    """Rolling history plus a sustained-depth alert."""

    def __init__(self, depth_threshold: int = 4, sustain_polls: int = 3,
                 history: int = 300) -> None:
        if depth_threshold < 1 or sustain_polls < 1 or history < 1:
            raise ValueError("threshold, sustain_polls and history must be >= 1")
        self.depth_threshold = depth_threshold
        self.sustain_polls = sustain_polls
        self._history: Deque[QueueSnapshot] = deque(maxlen=history)
        self._streak = 0
        self._alerting = False

    def observe(self, snapshot: QueueSnapshot) -> Alert | None:
        """Record a snapshot. Returns an Alert on the poll that first sustains the breach."""
        self._history.append(snapshot)
        if snapshot.queue_depth >= self.depth_threshold:
            self._streak += 1
        else:
            self._streak = 0
            self._alerting = False
        if self._streak >= self.sustain_polls and not self._alerting:
            self._alerting = True
            return Alert(
                kind="queue_depth",
                message=(f"queue depth >= {self.depth_threshold} for "
                         f"{self._streak} consecutive polls "
                         f"(now {snapshot.queue_depth})"),
                timestamp=snapshot.timestamp,
            )
        return None

    @property
    def alerting(self) -> bool:
        return self._alerting

    def history(self) -> list[QueueSnapshot]:
        return list(self._history)

    def peak_depth(self) -> int:
        return max((s.queue_depth for s in self._history), default=0)

    def mean_occupancy(self) -> float:
        if not self._history:
            return 0.0
        return sum(s.occupancy_pct for s in self._history) / len(self._history)
