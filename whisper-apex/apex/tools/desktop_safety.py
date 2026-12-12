"""APEX-045: Desktop safety controls & emergency stop for Whisper APEX.

Provides safety mechanisms for desktop automation including:
- Emergency stop with immediate halt
- Action rate limiting
- Coordinate bounds enforcement
- Audit logging of all input actions
- Configurable safety policies
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Dict, Any
from enum import Enum


class SafetyLevel(str, Enum):
    """Safety enforcement level."""
    PERMISSIVE = "permissive"      # Log only, no blocking
    STANDARD = "standard"          # Block dangerous actions
    STRICT = "strict"              # Block all unapproved actions
    LOCKDOWN = "lockdown"          # Block all actions


class EmergencyStopReason(str, Enum):
    """Reason for emergency stop activation."""
    MANUAL = "manual"
    RATE_LIMIT_EXCEEDED = "rate_limit_exceeded"
    BOUNDS_VIOLATION = "bounds_violation"
    UNAUTHORIZED_ACTION = "unauthorized_action"
    POLICY_VIOLATION = "policy_violation"
    EXTERNAL_SIGNAL = "external_signal"


@dataclass
class SafetyEvent:
    """Record of a safety-related event."""
    timestamp: float
    event_type: str
    action: str
    allowed: bool
    reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SafetyPolicy:
    """Configuration for safety controls."""
    max_actions_per_second: float = 10.0
    max_actions_per_minute: int = 300
    require_approval_for: List[str] = field(default_factory=lambda: ["click", "type", "drag"])
    blocked_coordinates: List[tuple[int, int, int, int]] = field(default_factory=list)  # (x1, y1, x2, y2) rectangles
    allowed_applications: Optional[List[str]] = None
    emergency_stop_enabled: bool = True
    safety_level: SafetyLevel = SafetyLevel.STANDARD


class RateLimiter:
    """Token bucket rate limiter for action throttling."""

    def __init__(self, rate_per_second: float, burst: int):
        self.rate = rate_per_second
        self.burst = burst
        self.tokens = float(burst)
        self.last_update = time.monotonic()
        self._lock = threading.Lock()

    def try_acquire(self, tokens: int = 1) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_update
            self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
            self.last_update = now

            if self.tokens >= tokens:
                self.tokens -= tokens
                return True
            return False

    def wait_for_tokens(self, tokens: int = 1, timeout: float = 5.0) -> bool:
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self.try_acquire(tokens):
                return True
            time.sleep(0.01)
        return False


class DesktopSafetyController:
    """Central safety controller for desktop automation."""

    def __init__(
        self,
        policy: Optional[SafetyPolicy] = None,
        screen_width: int = 1920,
        screen_height: int = 1080,
        emergency_callback: Optional[Callable[[EmergencyStopReason], None]] = None,
    ) -> None:
        self.policy = policy or SafetyPolicy()
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.emergency_callback = emergency_callback

        self._emergency_stop = False
        self._emergency_reason: Optional[EmergencyStopReason] = None
        self._lock = threading.RLock()

        # Rate limiters
        self._second_limiter = RateLimiter(
            self.policy.max_actions_per_second,
            int(self.policy.max_actions_per_second) + 1
        )
        self._minute_limiter = RateLimiter(
            self.policy.max_actions_per_minute / 60.0,
            self.policy.max_actions_per_minute
        )

        # Audit log
        self._audit_log: List[SafetyEvent] = []
        self._max_audit_entries = 10000

        # Action counters
        self._action_counts: Dict[str, int] = {}

    @property
    def is_emergency_stopped(self) -> bool:
        return self._emergency_stop

    @property
    def emergency_reason(self) -> Optional[EmergencyStopReason]:
        return self._emergency_reason

    def trigger_emergency_stop(self, reason: EmergencyStopReason) -> None:
        """Activate emergency stop."""
        with self._lock:
            if not self._emergency_stop:
                self._emergency_stop = True
                self._emergency_reason = reason
                self._log_event("emergency_stop", "emergency_stop", False, reason.value)
                if self.emergency_callback:
                    try:
                        self.emergency_callback(reason)
                    except Exception:
                        pass  # Never let callback errors propagate

    def reset_emergency_stop(self) -> None:
        """Reset emergency stop (requires manual intervention)."""
        with self._lock:
            self._emergency_stop = False
            self._emergency_reason = None
            self._log_event("emergency_reset", "emergency_reset", True, "manual reset")

    def check_coordinates(self, x: int, y: int) -> bool:
        """Check if coordinates are within bounds and not in blocked regions."""
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            return False

        for x1, y1, x2, y2 in self.policy.blocked_coordinates:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return False
        return True

    def check_rate_limit(self) -> bool:
        """Check if action is within rate limits."""
        return self._second_limiter.try_acquire() and self._minute_limiter.try_acquire()

    def check_approval_required(self, action: str) -> bool:
        """Check if action requires explicit approval."""
        return action in self.policy.require_approval_for

    def validate_action(
        self,
        action: str,
        x: Optional[int] = None,
        y: Optional[int] = None,
        approved: bool = False,
    ) -> tuple[bool, Optional[str]]:
        """Validate an action against safety policies.

        Returns:
            (allowed, reason_if_denied)
        """
        with self._lock:
            if self._emergency_stop:
                return False, f"Emergency stop active: {self._emergency_reason.value if self._emergency_reason else 'unknown'}"

            if self.policy.safety_level == SafetyLevel.LOCKDOWN:
                return False, "System in lockdown mode"

            if not self.check_rate_limit():
                self.trigger_emergency_stop(EmergencyStopReason.RATE_LIMIT_EXCEEDED)
                return False, "Rate limit exceeded"

            if x is not None and y is not None:
                if not self.check_coordinates(x, y):
                    self.trigger_emergency_stop(EmergencyStopReason.BOUNDS_VIOLATION)
                    return False, f"Coordinates ({x}, {y}) out of bounds or in blocked region"

            if self.check_approval_required(action) and not approved:
                if self.policy.safety_level in (SafetyLevel.STANDARD, SafetyLevel.STRICT):
                    return False, f"Action '{action}' requires approval"

            if self.policy.safety_level == SafetyLevel.PERMISSIVE:
                # In permissive mode, log but allow
                self._log_event("action_allowed", action, True, "permissive mode")
                return True, None

            self._log_event("action_allowed", action, True, None)
            return True, None

    def record_action(self, action: str, x: Optional[int] = None, y: Optional[int] = None) -> None:
        """Record a completed action for audit."""
        with self._lock:
            self._action_counts[action] = self._action_counts.get(action, 0) + 1
            self._log_event("action_executed", action, True, None, {"x": x, "y": y})

    def _log_event(
        self,
        event_type: str,
        action: str,
        allowed: bool,
        reason: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        event = SafetyEvent(
            timestamp=time.time(),
            event_type=event_type,
            action=action,
            allowed=allowed,
            reason=reason,
            metadata=metadata or {},
        )
        self._audit_log.append(event)
        if len(self._audit_log) > self._max_audit_entries:
            self._audit_log = self._audit_log[-self._max_audit_entries:]

    def get_audit_log(self, limit: int = 100) -> List[SafetyEvent]:
        """Get recent audit log entries."""
        with self._lock:
            return self._audit_log[-limit:]

    def get_action_counts(self) -> Dict[str, int]:
        """Get action execution counts."""
        with self._lock:
            return dict(self._action_counts)

    def update_policy(self, policy: SafetyPolicy) -> None:
        """Update safety policy."""
        with self._lock:
            self.policy = policy
            self._second_limiter = RateLimiter(
                policy.max_actions_per_second,
                int(policy.max_actions_per_second) + 1
            )
            self._minute_limiter = RateLimiter(
                policy.max_actions_per_minute / 60.0,
                policy.max_actions_per_minute
            )

    def get_status(self) -> Dict[str, Any]:
        """Get current safety controller status."""
        with self._lock:
            return {
                "emergency_stop": self._emergency_stop,
                "emergency_reason": self._emergency_reason.value if self._emergency_reason else None,
                "safety_level": self.policy.safety_level.value,
                "action_counts": dict(self._action_counts),
                "audit_entries": len(self._audit_log),
            }


# Default controller instance
default_safety_controller = DesktopSafetyController()

__all__ = [
    "SafetyLevel",
    "EmergencyStopReason",
    "SafetyEvent",
    "SafetyPolicy",
    "RateLimiter",
    "DesktopSafetyController",
    "default_safety_controller",
]
