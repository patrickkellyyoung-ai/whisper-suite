"""APEX-049: Temporary expiring capability grants with strict TTL expiration."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, FrozenSet, Iterable


class GrantExpiredError(PermissionError):
    """Raised when a capability grant has expired or been revoked."""


@dataclass(frozen=True)
class CapabilityGrant:
    grant_id: str
    subject: str
    capabilities: FrozenSet[str]
    issued_at: float
    expires_at: float


class GrantRegistry:
    """Issues and verifies scoped, time-bounded capability grants."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._grants: Dict[str, CapabilityGrant] = {}

    def issue(self, subject: str, capabilities: Iterable[str], ttl_seconds: float) -> CapabilityGrant:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        now = self._clock()
        grant = CapabilityGrant(
            grant_id=f"grt_{uuid.uuid4().hex[:12]}",
            subject=subject,
            capabilities=frozenset(capabilities),
            issued_at=now,
            expires_at=now + ttl_seconds,
        )
        self._grants[grant.grant_id] = grant
        return grant

    def verify(self, grant_id: str, capability: str) -> CapabilityGrant:
        grant = self._grants.get(grant_id)
        if grant is None:
            raise GrantExpiredError(f"Unknown or revoked grant: {grant_id}")
        if self._clock() >= grant.expires_at:
            self._grants.pop(grant_id, None)
            raise GrantExpiredError(f"Grant expired: {grant_id}")
        if capability not in grant.capabilities:
            raise PermissionError(f"Capability {capability!r} not in grant {grant_id}")
        return grant
