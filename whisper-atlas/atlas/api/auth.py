"""API rate limits and optional local API key auth for Whisper ATLAS.

Defaults to localhost-only safe binding. In LAN mode, requires a Bearer token
and enforces per-client rate limits, returning 401 for unauthorized requests
and 429 when rate-limited.
"""
from __future__ import annotations

import hmac
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

LOCALHOST_ADDRS = {"127.0.0.1", "::1", "localhost"}


@dataclass
class AuthConfig:
    """Configuration for API authentication and rate limiting."""

    bind_host: str = "127.0.0.1"
    api_key: Optional[str] = None
    rate_limit_rpm: int = 120
    allow_localhost_unauthenticated: bool = True

    @property
    def is_lan_mode(self) -> bool:
        return self.bind_host not in LOCALHOST_ADDRS


class SlidingWindowRateLimiter:
    """Per-client sliding-window (60s) request rate limiter."""

    def __init__(self, rpm: int = 120, window_s: float = 60.0) -> None:
        self.rpm = max(1, int(rpm))
        self.window_s = float(window_s)
        self._hits: Dict[str, Deque[float]] = {}

    def allow(self, client_id: str, now: Optional[float] = None) -> Tuple[bool, float]:
        ts = time.monotonic() if now is None else float(now)
        q = self._hits.setdefault(client_id, deque())
        cutoff = ts - self.window_s
        while q and q[0] <= cutoff:
            q.popleft()
        if len(q) >= self.rpm:
            retry_after = max(0.01, self.window_s - (ts - q[0]))
            return False, retry_after
        q.append(ts)
        return True, 0.0


@dataclass
class AuthGuard:
    """Validates Bearer tokens and enforces per-client rate limits."""

    config: AuthConfig = field(default_factory=AuthConfig)
    limiter: SlidingWindowRateLimiter = field(init=False)

    def __post_init__(self) -> None:
        self.limiter = SlidingWindowRateLimiter(rpm=self.config.rate_limit_rpm)

    @staticmethod
    def _extract_bearer(authorization_header: Optional[str]) -> Optional[str]:
        if not authorization_header:
            return None
        parts = authorization_header.strip().split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer":
            return None
        return parts[1].strip()

    def check_request(
        self,
        client_host: str,
        authorization_header: Optional[str] = None,
        now: Optional[float] = None,
    ) -> Tuple[int, str]:
        """Return (http_status, reason). 200=OK, 401=Unauthorized, 429=Too Many Requests."""
        is_local = client_host in LOCALHOST_ADDRS

        if self.config.api_key:
            if not (is_local and self.config.allow_localhost_unauthenticated):
                token = self._extract_bearer(authorization_header)
                if not token or not hmac.compare_digest(token, self.config.api_key):
                    return 401, "unauthorized: invalid or missing bearer token"
        elif self.config.is_lan_mode and not is_local:
            # Fail-closed in LAN mode if no API key was configured
            return 401, "unauthorized: LAN access requires configured api_key"

        allowed, retry_after = self.limiter.allow(client_host, now=now)
        if not allowed:
            return 429, f"rate limit exceeded; retry after {retry_after:.2f}s"

        return 200, "ok"


def main() -> int:
    # 1. Default localhost-only safe binding
    default_cfg = AuthConfig()
    assert not default_cfg.is_lan_mode
    local_guard = AuthGuard(default_cfg)
    assert local_guard.check_request("127.0.0.1")[0] == 200

    # 2. LAN mode with Bearer token: unauthorized LAN request returns 401
    lan_guard = AuthGuard(
        AuthConfig(bind_host="0.0.0.0", api_key="secret-atlas-key", rate_limit_rpm=3)
    )
    status_no_auth, _ = lan_guard.check_request("192.168.1.50", None)
    assert status_no_auth == 401, f"Expected 401, got {status_no_auth}"

    status_bad_auth, _ = lan_guard.check_request("192.168.1.50", "Bearer wrong-key")
    assert status_bad_auth == 401, f"Expected 401, got {status_bad_auth}"

    # 3. Valid Bearer token returns 200 until rate limit (rpm=3) triggers 429
    for i in range(3):
        st, _ = lan_guard.check_request("192.168.1.50", "Bearer secret-atlas-key", now=100.0 + i)
        assert st == 200, f"Expected 200 on request {i}, got {st}"

    st_429, _ = lan_guard.check_request("192.168.1.50", "Bearer secret-atlas-key", now=103.0)
    assert st_429 == 429, f"Expected 429, got {st_429}"

    print("ATLAS-238 AUTH GUARD PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
