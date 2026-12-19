"""Request logging, CORS & rate-limit middleware for `whisper serve` (WHISP-498)."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class RequestRecord:
    method: str
    path: str
    client_ip: str
    status_code: int
    duration_ms: float


class RequestLogger:
    """In-memory structured request logger for `whisper serve`."""

    def __init__(self, max_records: int = 1000) -> None:
        self._records: Deque[RequestRecord] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    def record(self, method: str, path: str, client_ip: str, status_code: int, duration_ms: float) -> RequestRecord:
        rec = RequestRecord(
            method=method.upper(),
            path=path,
            client_ip=client_ip,
            status_code=status_code,
            duration_ms=round(duration_ms, 3),
        )
        with self._lock:
            self._records.append(rec)
        return rec

    def recent(self, limit: int = 50) -> List[RequestRecord]:
        with self._lock:
            items = list(self._records)
        return items[-limit:]


@dataclass(frozen=True)
class CorsConfig:
    allowed_origins: Tuple[str, ...] = ("*",)
    allowed_methods: Tuple[str, ...] = ("GET", "POST", "PUT", "DELETE", "OPTIONS")
    allowed_headers: Tuple[str, ...] = ("Content-Type", "Authorization")
    allow_credentials: bool = False


def apply_cors_headers(
    headers: Dict[str, str],
    origin: Optional[str],
    config: CorsConfig,
) -> Dict[str, str]:
    """Attach CORS headers to a response header dict."""
    out = dict(headers)
    if "*" in config.allowed_origins:
        out["Access-Control-Allow-Origin"] = "*"
    elif origin and origin in config.allowed_origins:
        out["Access-Control-Allow-Origin"] = origin
        out["Vary"] = "Origin"
    else:
        return out

    out["Access-Control-Allow-Methods"] = ", ".join(config.allowed_methods)
    out["Access-Control-Allow-Headers"] = ", ".join(config.allowed_headers)
    if config.allow_credentials and out.get("Access-Control-Allow-Origin") != "*":
        out["Access-Control-Allow-Credentials"] = "true"
    return out


class SlidingWindowRateLimiter:
    """Per-client sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = 60,
        window_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0 or window_s <= 0:
            raise ValueError("max_requests and window_s must be positive")
        self.max_requests = max_requests
        self.window_s = window_s
        self._clock = clock
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client_ip: str) -> Tuple[bool, int, float]:
        now = self._clock()
        cutoff = now - self.window_s
        with self._lock:
            q = self._hits.setdefault(client_ip, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(0.0, q[0] + self.window_s - now)
                return False, 0, round(retry_after, 3)
            q.append(now)
            remaining = self.max_requests - len(q)
            return True, remaining, 0.0


class MiddlewareChain:
    """Composes rate limiting, CORS headers, and request logging."""

    def __init__(
        self,
        logger: Optional[RequestLogger] = None,
        cors: Optional[CorsConfig] = None,
        rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    ) -> None:
        self.logger = logger or RequestLogger()
        self.cors = cors or CorsConfig()
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter()

    def handle(
        self,
        method: str,
        path: str,
        client_ip: str,
        origin: Optional[str],
        handler: Callable[[], Tuple[int, Dict[str, str], bytes]],
    ) -> Tuple[int, Dict[str, str], bytes]:
        t0 = time.monotonic()
        allowed, remaining, retry_after = self.rate_limiter.allow(client_ip)
        if not allowed:
            headers = apply_cors_headers({"Retry-After": str(retry_after)}, origin, self.cors)
            self.logger.record(method, path, client_ip, 429, (time.monotonic() - t0) * 1000.0)
            return 429, headers, b"Too Many Requests"

        if method.upper() == "OPTIONS":
            headers = apply_cors_headers({"X-RateLimit-Remaining": str(remaining)}, origin, self.cors)
            self.logger.record(method, path, client_ip, 204, (time.monotonic() - t0) * 1000.0)
            return 204, headers, b""

        status, resp_headers, body = handler()
        headers = apply_cors_headers(resp_headers, origin, self.cors)
        headers["X-RateLimit-Remaining"] = str(remaining)
        self.logger.record(method, path, client_ip, status, (time.monotonic() - t0) * 1000.0)
        return status, headers, body
