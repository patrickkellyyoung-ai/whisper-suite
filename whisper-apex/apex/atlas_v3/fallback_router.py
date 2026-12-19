"""Automatic fallback router: ATLAS -> Ollama -> Cloud on timeout (APEX2-074-R2).

FallbackRouter sends a request to the first tier and waits at most that tier's
timeout. A tier that times out or raises moves the request to the next tier.
Every attempt is recorded. The cloud tier is skipped unless cloud was enabled
explicitly, matching the backend switcher's privacy default.

Timeouts are enforced in wall-clock time. Each attempt runs on a worker
thread, and a tier that overruns is abandoned, not waited for. A late result
from an abandoned tier is discarded.
"""

from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

TIER_ATLAS = "atlas"
TIER_OLLAMA = "ollama"
TIER_CLOUD = "cloud"
TIER_ORDER = (TIER_ATLAS, TIER_OLLAMA, TIER_CLOUD)

OUTCOME_OK = "ok"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_ERROR = "error"
OUTCOME_SKIPPED = "skipped"

ERR_ALL_FAILED = "all_tiers_failed"


class RouterError(Exception):
    def __init__(self, code: str, message: str, attempts: List["Attempt"]):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.attempts = attempts


@dataclass(frozen=True)
class Attempt:
    tier: str
    outcome: str
    elapsed_s: float
    detail: str = ""


@dataclass
class RouteResult:
    tier: str
    value: object
    attempts: List[Attempt] = field(default_factory=list)


Backend = Callable[[str], object]


class FallbackRouter:
    def __init__(
        self,
        backends: dict,
        timeouts: dict,
        cloud_enabled: bool = False,
    ):
        for tier in TIER_ORDER:
            if tier not in backends or tier not in timeouts:
                raise ValueError(f"tier {tier!r} needs both a backend and a timeout")
            if timeouts[tier] <= 0:
                raise ValueError(f"timeout for {tier!r} must be positive")
        self._backends = backends
        self._timeouts = timeouts
        self._cloud_enabled = cloud_enabled
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)

    def enable_cloud(self, enabled: bool) -> None:
        self._cloud_enabled = bool(enabled)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def route(self, prompt: str, tiers: Optional[tuple] = None) -> RouteResult:
        order = tiers if tiers is not None else TIER_ORDER
        attempts: List[Attempt] = []
        for tier in order:
            if tier not in self._backends:
                raise ValueError(f"unknown tier {tier!r}")
            if tier == TIER_CLOUD and not self._cloud_enabled:
                attempts.append(Attempt(tier, OUTCOME_SKIPPED, 0.0, "cloud not enabled"))
                continue
            start = time.monotonic()
            future = self._pool.submit(self._backends[tier], prompt)
            try:
                value = future.result(timeout=self._timeouts[tier])
            except concurrent.futures.TimeoutError:
                future.cancel()
                attempts.append(Attempt(tier, OUTCOME_TIMEOUT, time.monotonic() - start,
                                        f"over {self._timeouts[tier]}s"))
                continue
            except Exception as exc:  # noqa: BLE001 - any tier failure moves on
                attempts.append(Attempt(tier, OUTCOME_ERROR, time.monotonic() - start,
                                        f"{type(exc).__name__}: {exc}"))
                continue
            attempts.append(Attempt(tier, OUTCOME_OK, time.monotonic() - start))
            return RouteResult(tier=tier, value=value, attempts=attempts)
        raise RouterError(ERR_ALL_FAILED, "no tier produced an answer", attempts)


def main() -> int:
    """Run the APEX2-074-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_074_fallback_router.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-074-R2 PASS: ATLAS -> Ollama -> Cloud fallback router verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
