"""Acceptance test for WHISP-498: Request logging, CORS & rate-limit middleware."""

from __future__ import annotations

import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from whisper_lang.web.middleware import (  # noqa: E402
    CorsConfig,
    MiddlewareChain,
    RequestLogger,
    SlidingWindowRateLimiter,
)


def test_middleware_chain_logging_cors_and_rate_limit() -> None:
    now = [100.0]
    limiter = SlidingWindowRateLimiter(max_requests=2, window_s=10.0, clock=lambda: now[0])
    cors = CorsConfig(allowed_origins=("http://localhost:3000",), allow_credentials=True)
    logger = RequestLogger()
    chain = MiddlewareChain(logger=logger, cors=cors, rate_limiter=limiter)

    # 1. Preflight OPTIONS
    st, hdrs, body = chain.handle("OPTIONS", "/api/run", "10.0.0.1", "http://localhost:3000", lambda: (200, {}, b"ok"))
    assert st == 204
    assert hdrs["Access-Control-Allow-Origin"] == "http://localhost:3000"
    assert hdrs["Access-Control-Allow-Credentials"] == "true"

    # 2. Normal GET
    st, hdrs, body = chain.handle("GET", "/api/run", "10.0.0.1", "http://localhost:3000", lambda: (200, {}, b"ok"))
    assert st == 200
    assert hdrs["X-RateLimit-Remaining"] == "0"

    # 3. Exceeded -> 429
    st, hdrs, body = chain.handle("GET", "/api/run", "10.0.0.1", "http://localhost:3000", lambda: (200, {}, b"ok"))
    assert st == 429
    assert "Retry-After" in hdrs

    # 4. Window slides -> allowed again
    now[0] = 111.0
    st, hdrs, body = chain.handle("GET", "/api/run", "10.0.0.1", "http://localhost:3000", lambda: (200, {}, b"ok"))
    assert st == 200

    recs = logger.recent()
    assert [r.status_code for r in recs] == [204, 200, 429, 200]


if __name__ == "__main__":
    test_middleware_chain_logging_cors_and_rate_limit()
    print("WHISP-498 PASS: request logging, CORS & rate-limit middleware verified.")