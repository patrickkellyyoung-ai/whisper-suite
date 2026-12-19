"""MCP notification stream handler: progress and log messages (APEX2-062-R2).

MCP servers push JSON-RPC notifications (messages with a ``method`` and no
``id``) while a request is still running. This module handles two of them:

  * ``notifications/progress``: ``params = {progressToken, progress, total?, message?}``
    Progress must not move backwards for a given token; regressions are dropped
    and counted, so a late or reordered message never rewinds the UI.
  * ``notifications/message``: ``params = {level, logger?, data}``
    ``level`` must be one of the RFC 5424 levels MCP uses. Messages below the
    handler's minimum level are filtered out.

Anything else is reported as ``ignored`` rather than silently swallowed.
Subscribers are called synchronously; a failing subscriber is isolated and its
error recorded, so one bad listener cannot block the others.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

LOG_LEVELS = (
    "debug", "info", "notice", "warning", "error", "critical", "alert", "emergency",
)
_LEVEL_RANK = {name: i for i, name in enumerate(LOG_LEVELS)}

PROGRESS = "notifications/progress"
MESSAGE = "notifications/message"


class NotificationError(Exception):
    """Raised for invalid configuration (not for malformed incoming messages)."""


@dataclass(frozen=True)
class ProgressEvent:
    token: Any
    progress: float
    total: Optional[float]
    message: Optional[str]

    @property
    def fraction(self) -> Optional[float]:
        if self.total is None or self.total <= 0:
            return None
        return min(1.0, self.progress / self.total)


@dataclass(frozen=True)
class LogEvent:
    level: str
    logger: Optional[str]
    data: Any


@dataclass
class HandlerStats:
    progress_delivered: int = 0
    progress_regressions_dropped: int = 0
    logs_delivered: int = 0
    logs_below_threshold: int = 0
    ignored: int = 0
    subscriber_errors: List[str] = field(default_factory=list)


class NotificationHandler:
    def __init__(self, min_level: str = "info") -> None:
        if min_level not in _LEVEL_RANK:
            raise NotificationError(f"unknown log level: {min_level!r}")
        self._min_rank = _LEVEL_RANK[min_level]
        self._lock = threading.Lock()
        self._progress_subs: List[Callable[[ProgressEvent], None]] = []
        self._log_subs: List[Callable[[LogEvent], None]] = []
        self._last_progress: Dict[str, float] = {}
        self.stats = HandlerStats()

    def on_progress(self, fn: Callable[[ProgressEvent], None]) -> None:
        with self._lock:
            self._progress_subs.append(fn)

    def on_log(self, fn: Callable[[LogEvent], None]) -> None:
        with self._lock:
            self._log_subs.append(fn)

    def handle(self, message: Dict[str, Any]) -> str:
        """Process one incoming message. Returns 'progress', 'log', 'dropped' or 'ignored'."""
        if not isinstance(message, dict) or "id" in message:
            with self._lock:
                self.stats.ignored += 1
            return "ignored"
        method = message.get("method")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if method == PROGRESS:
            return self._handle_progress(params)
        if method == MESSAGE:
            return self._handle_log(params)
        with self._lock:
            self.stats.ignored += 1
        return "ignored"

    def _handle_progress(self, params: Dict[str, Any]) -> str:
        token = params.get("progressToken")
        progress = params.get("progress")
        total = params.get("total")
        if token is None or isinstance(progress, bool) or not isinstance(progress, (int, float)):
            with self._lock:
                self.stats.ignored += 1
            return "ignored"
        key = repr(token)
        with self._lock:
            last = self._last_progress.get(key)
            if last is not None and progress < last:
                self.stats.progress_regressions_dropped += 1
                return "dropped"
            self._last_progress[key] = float(progress)
            event = ProgressEvent(
                token=token,
                progress=float(progress),
                total=float(total) if isinstance(total, (int, float)) and not isinstance(total, bool) else None,
                message=params.get("message") if isinstance(params.get("message"), str) else None,
            )
            subs = list(self._progress_subs)
            self.stats.progress_delivered += 1
        self._fan_out(subs, event)
        return "progress"

    def _handle_log(self, params: Dict[str, Any]) -> str:
        level = params.get("level")
        if level not in _LEVEL_RANK:
            with self._lock:
                self.stats.ignored += 1
            return "ignored"
        with self._lock:
            if _LEVEL_RANK[level] < self._min_rank:
                self.stats.logs_below_threshold += 1
                return "dropped"
            logger = params.get("logger") if isinstance(params.get("logger"), str) else None
            event = LogEvent(level=level, logger=logger, data=params.get("data"))
            subs = list(self._log_subs)
            self.stats.logs_delivered += 1
        self._fan_out(subs, event)
        return "log"

    def _fan_out(self, subs, event) -> None:
        for fn in subs:
            try:
                fn(event)
            except Exception as exc:  # isolate listeners from each other
                with self._lock:
                    self.stats.subscriber_errors.append(f"{type(exc).__name__}: {exc}")


def main() -> int:
    h = NotificationHandler(min_level="warning")
    seen = []
    h.on_progress(lambda e: seen.append(("p", e.progress)))
    h.on_log(lambda e: seen.append(("l", e.level)))
    h.handle({"jsonrpc": "2.0", "method": PROGRESS, "params": {"progressToken": "t", "progress": 1, "total": 2}})
    h.handle({"jsonrpc": "2.0", "method": MESSAGE, "params": {"level": "error", "data": "boom"}})
    h.handle({"jsonrpc": "2.0", "method": MESSAGE, "params": {"level": "info", "data": "quiet"}})
    assert seen == [("p", 1.0), ("l", "error")], seen
    print("mcp_notifications self-check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
