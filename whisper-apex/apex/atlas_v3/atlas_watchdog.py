"""ATLAS v3 server health watchdog & one-click restart helper (APEX2-081-R2).

Monitors the local ATLAS server's health endpoint, classifies consecutive
probe results, and can trigger a restart when the server is declared DOWN.
Every side effect (probing, restarting, sleeping, time) is injected so the
same logic runs against a live server, a test fixture, or a fake clock.

State machine:
    UNKNOWN -> HEALTHY      after ``success_threshold`` healthy probes
    HEALTHY -> DEGRADED     on transient probe failures / degraded payload
    DEGRADED -> DOWN        after ``failure_threshold`` consecutive failures
    DOWN -> RESTARTING      when ``restart_if_needed`` spends a restart slot
    RESTARTING -> UNKNOWN   after the restart call returns (probe again)

Restarts are rate limited: at most ``max_restarts`` within ``restart_window_s``
and no more often than once per ``cooldown_s``. ``one_click_restart`` is the
operator override and bypasses the cooldown/budget but is still recorded.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, List, Mapping, Optional

DEFAULT_ENDPOINT = "/v1/atlas/health"
DEFAULT_PORT = 18950

STATE_UNKNOWN = "unknown"
STATE_HEALTHY = "healthy"
STATE_DEGRADED = "degraded"
STATE_DOWN = "down"
STATE_RESTARTING = "restarting"

HEALTHY_STATUSES = frozenset({"ok", "healthy", "ready"})
DEGRADED_STATUSES = frozenset({"degraded", "loading", "overloaded"})


class WatchdogError(ValueError):
    """Raised when a health payload is invalid or configuration is bad."""


class HealthError(WatchdogError):
    """Raised when a health payload is missing fields or out of range."""


def _finite_number(value: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HealthError(f"{name!r} must be a number, got {type(value).__name__}")
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")) or not lo <= value <= hi:
        raise HealthError(f"{name!r}={value} outside [{lo}, {hi}]")
    return value


@dataclass(frozen=True)
class HealthReport:
    timestamp: float
    status: str
    healthy: bool
    model: Optional[str]
    port: int
    uptime_s: float
    vram_used_mb: Optional[float]
    vram_total_mb: Optional[float]
    queue_depth: Optional[int]
    latency_ms: float

    @property
    def vram_used_pct(self) -> Optional[float]:
        if self.vram_used_mb is None or not self.vram_total_mb:
            return None
        return 100.0 * self.vram_used_mb / self.vram_total_mb


def parse_health(payload: Any, timestamp: float, latency_ms: float = 0.0) -> HealthReport:
    """Validate a decoded health body into a ``HealthReport``."""
    if not isinstance(payload, Mapping):
        raise HealthError("health payload is not a JSON object")
    status = payload.get("status")
    if not isinstance(status, str):
        raise HealthError("'status' must be a string")
    status = status.strip().lower()
    if status not in HEALTHY_STATUSES and status not in DEGRADED_STATUSES:
        raise HealthError(f"unknown health status {status!r}")

    model = payload.get("model")
    if model is not None and not isinstance(model, str):
        raise HealthError("'model' must be a string or null")

    port = payload.get("port")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise HealthError(f"'port' must be an integer in [1, 65535], got {port!r}")

    if "uptime_s" not in payload:
        raise HealthError("health payload missing 'uptime_s'")
    uptime_s = _finite_number(payload["uptime_s"], "uptime_s", 0.0, 1e12)

    vram_used = vram_total = None
    if payload.get("vram_used_mb") is not None:
        vram_used = _finite_number(payload["vram_used_mb"], "vram_used_mb", 0.0, 1e9)
    if payload.get("vram_total_mb") is not None:
        vram_total = _finite_number(payload["vram_total_mb"], "vram_total_mb", 1e-6, 1e9)
    if vram_used is not None and vram_total is not None and vram_used > vram_total:
        raise HealthError("vram_used_mb exceeds vram_total_mb")

    queue_depth = None
    if payload.get("queue_depth") is not None:
        qd = payload["queue_depth"]
        if isinstance(qd, bool) or not isinstance(qd, int) or qd < 0:
            raise HealthError(f"'queue_depth' must be a non-negative integer, got {qd!r}")
        queue_depth = qd

    latency_ms = _finite_number(latency_ms, "latency_ms", 0.0, 1e9)
    return HealthReport(
        timestamp=timestamp,
        status=status,
        healthy=status in HEALTHY_STATUSES,
        model=model,
        port=port,
        uptime_s=uptime_s,
        vram_used_mb=vram_used,
        vram_total_mb=vram_total,
        queue_depth=queue_depth,
        latency_ms=latency_ms,
    )


@dataclass(frozen=True)
class CheckRecord:
    timestamp: float
    ok: bool
    state: str
    latency_ms: float
    detail: str
    report: Optional[HealthReport] = None


@dataclass(frozen=True)
class RestartRecord:
    timestamp: float
    reason: str
    attempt: int
    success: bool
    detail: str


@dataclass(frozen=True)
class RestartResult:
    started: bool
    healthy: bool
    elapsed_s: float
    attempts: int
    detail: str


class ServerWatchdog:
    """Tracks ATLAS server health and decides when a restart is warranted."""

    def __init__(
        self,
        probe: Callable[[str], Any],
        restart: Optional[Callable[[], Any]] = None,
        endpoint: str = DEFAULT_ENDPOINT,
        failure_threshold: int = 3,
        success_threshold: int = 2,
        max_restarts: int = 3,
        restart_window_s: float = 300.0,
        cooldown_s: float = 10.0,
        history: int = 100,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        if not callable(probe):
            raise WatchdogError("probe must be callable")
        if failure_threshold < 1 or success_threshold < 1:
            raise WatchdogError("thresholds must be >= 1")
        if max_restarts < 0:
            raise WatchdogError("max_restarts must be >= 0")
        if restart_window_s <= 0:
            raise WatchdogError("restart_window_s must be positive")
        if cooldown_s < 0:
            raise WatchdogError("cooldown_s must be >= 0")
        if history < 1:
            raise WatchdogError("history must be >= 1")
        self._probe = probe
        self._restart = restart
        self._endpoint = endpoint
        self._failure_threshold = failure_threshold
        self._success_threshold = success_threshold
        self._max_restarts = max_restarts
        self._restart_window_s = restart_window_s
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._monotonic = monotonic
        self._lock = threading.Lock()
        self._state = STATE_UNKNOWN
        self._failures = 0
        self._successes = 0
        self._last_report: Optional[HealthReport] = None
        self._last_error: Optional[str] = None
        self._last_check_ts: Optional[float] = None
        self._restart_times: Deque[float] = deque()
        self._last_restart_at: Optional[float] = None
        self._restart_history: List[RestartRecord] = []
        self._history: Deque[CheckRecord] = deque(maxlen=history)

    # ---- inspection -----------------------------------------------------

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def history(self) -> List[CheckRecord]:
        with self._lock:
            return list(self._history)

    @property
    def restart_history(self) -> List[RestartRecord]:
        with self._lock:
            return list(self._restart_history)

    def status(self) -> dict:
        """Snapshot for the Studio status strip."""
        with self._lock:
            now = self._clock()
            self._prune_restarts(now)
            return {
                "state": self._state,
                "healthy": self._state == STATE_HEALTHY,
                "consecutive_failures": self._failures,
                "consecutive_successes": self._successes,
                "last_report": self._last_report,
                "last_error": self._last_error,
                "last_check_ts": self._last_check_ts,
                "restarts_in_window": len(self._restart_times),
                "restart_budget_remaining": max(0, self._max_restarts - len(self._restart_times)),
                "total_restarts": len(self._restart_history),
            }

    def _prune_restarts(self, now: float) -> None:
        cutoff = now - self._restart_window_s
        while self._restart_times and self._restart_times[0] < cutoff:
            self._restart_times.popleft()

    # ---- probing --------------------------------------------------------

    def check_once(self) -> CheckRecord:
        """Probe the server once and fold the result into the state machine."""
        started = self._monotonic()
        try:
            payload = self._probe(self._endpoint)
            latency_ms = max(0.0, (self._monotonic() - started) * 1000.0)
            report = parse_health(payload, self._clock(), latency_ms)
        except Exception as exc:  # noqa: BLE001 - any probe/parse fault is a failed check
            detail = f"{type(exc).__name__}: {exc}"
            with self._lock:
                self._failures += 1
                self._successes = 0
                self._last_error = detail
                self._last_check_ts = self._clock()
                if self._failures >= self._failure_threshold:
                    self._state = STATE_DOWN
                elif self._state in (STATE_HEALTHY, STATE_DEGRADED):
                    self._state = STATE_DEGRADED
                record = CheckRecord(
                    timestamp=self._last_check_ts,
                    ok=False,
                    state=self._state,
                    latency_ms=0.0,
                    detail=detail,
                )
                self._history.append(record)
            return record

        with self._lock:
            now = self._clock()
            self._last_check_ts = now
            self._last_report = report
            if report.healthy:
                self._failures = 0
                self._successes += 1
                self._last_error = None
                if self._successes >= self._success_threshold:
                    self._state = STATE_HEALTHY
            else:
                self._failures = 0
                self._successes = 0
                self._last_error = f"status={report.status}"
                self._state = STATE_DEGRADED
            record = CheckRecord(
                timestamp=now,
                ok=report.healthy,
                state=self._state,
                latency_ms=report.latency_ms,
                detail=report.status,
                report=report,
            )
            self._history.append(record)
        return record

    # ---- restarting -----------------------------------------------------

    def _invoke_restart(self) -> tuple[bool, str]:
        if self._restart is None:
            return False, "no restart handler configured"
        try:
            result = self._restart()
        except Exception as exc:  # noqa: BLE001 - restart faults are reported, not raised
            return False, f"{type(exc).__name__}: {exc}"
        if result is False:
            return False, "restart handler returned False"
        healthy_attr = getattr(result, "healthy", None)
        if healthy_attr is False:
            detail = getattr(result, "detail", "restart did not reach healthy state")
            return False, str(detail)
        return True, "restart completed"

    def restart_if_needed(self) -> Optional[RestartRecord]:
        """Restart only when DOWN, within budget and after cooldown."""
        with self._lock:
            if self._state != STATE_DOWN:
                return None
            now = self._clock()
            self._prune_restarts(now)
            attempt = len(self._restart_times) + 1
            if len(self._restart_times) >= self._max_restarts:
                record = RestartRecord(
                    timestamp=now,
                    reason="down",
                    attempt=attempt,
                    success=False,
                    detail="restart budget exhausted for window",
                )
                self._restart_history.append(record)
                return record
            if self._last_restart_at is not None and now - self._last_restart_at < self._cooldown_s:
                return None
            self._restart_times.append(now)
            self._last_restart_at = now
            self._state = STATE_RESTARTING

        success, detail = self._invoke_restart()
        with self._lock:
            record = RestartRecord(
                timestamp=self._clock(),
                reason="down",
                attempt=attempt,
                success=success,
                detail=detail,
            )
            self._restart_history.append(record)
            self._failures = 0
            self._successes = 0
            self._state = STATE_UNKNOWN if success else STATE_DOWN
            if not success:
                self._last_error = detail
        return record

    def one_click_restart(self) -> RestartRecord:
        """Operator override: restart now, regardless of state or cooldown."""
        with self._lock:
            now = self._clock()
            self._restart_times.append(now)
            self._last_restart_at = now
            attempt = len(self._restart_history) + 1
            self._state = STATE_RESTARTING
            previous_state = self._state

        success, detail = self._invoke_restart()
        with self._lock:
            record = RestartRecord(
                timestamp=self._clock(),
                reason="manual",
                attempt=attempt,
                success=success,
                detail=detail,
            )
            self._restart_history.append(record)
            self._failures = 0
            self._successes = 0
            self._state = STATE_UNKNOWN if success else STATE_DOWN
            if not success:
                self._last_error = detail
            _ = previous_state
        return record

    # ---- loop -----------------------------------------------------------

    def run(
        self,
        interval_s: float,
        stop: threading.Event,
        sleep: Optional[Callable[[float], None]] = None,
        max_checks: Optional[int] = None,
        auto_restart: bool = True,
    ) -> int:
        """Check until ``stop`` is set or ``max_checks`` is reached. Returns checks run."""
        if interval_s <= 0:
            raise WatchdogError("interval_s must be positive")
        if max_checks is not None and max_checks < 1:
            raise WatchdogError("max_checks must be >= 1 when given")
        do_sleep = sleep or stop.wait
        checks = 0
        while not stop.is_set():
            if max_checks is not None and checks >= max_checks:
                break
            record = self.check_once()
            checks += 1
            if auto_restart and record.state == STATE_DOWN:
                self.restart_if_needed()
            if stop.is_set():
                break
            if max_checks is not None and checks >= max_checks:
                break
            do_sleep(interval_s)
        return checks


def build_launch_command(
    python_exe: str,
    port: int = DEFAULT_PORT,
    model_path: Optional[str] = None,
    host: str = "127.0.0.1",
    extra_args: tuple = (),
) -> List[str]:
    """Build the argv used to launch the ATLAS v3 server for a restart."""
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
        raise WatchdogError(f"port must be in [1, 65535], got {port!r}")
    if not python_exe or not isinstance(python_exe, str):
        raise WatchdogError("python_exe must be a non-empty string")
    cmd = [python_exe, "-m", "atlas.server", "--host", host, "--port", str(port)]
    if model_path:
        cmd += ["--model", model_path]
    cmd += [str(a) for a in extra_args]
    return cmd


class RestartHelper:
    """One-click restart: stop old process, start new, wait until healthy."""

    def __init__(
        self,
        start: Callable[[], Any],
        stop: Optional[Callable[[], Any]] = None,
        probe: Optional[Callable[[str], Any]] = None,
        endpoint: str = DEFAULT_ENDPOINT,
        health_timeout_s: float = 30.0,
        poll_interval_s: float = 0.5,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if health_timeout_s <= 0:
            raise WatchdogError("health_timeout_s must be positive")
        if poll_interval_s <= 0:
            raise WatchdogError("poll_interval_s must be positive")
        self._start = start
        self._stop = stop
        self._probe = probe
        self._endpoint = endpoint
        self._timeout = health_timeout_s
        self._poll = poll_interval_s
        self._clock = clock
        self._monotonic = monotonic
        self._sleep = sleep

    def restart(self) -> RestartResult:
        t0 = self._monotonic()

        def elapsed() -> float:
            return max(0.0, self._monotonic() - t0)

        if self._stop is not None:
            try:
                self._stop()
            except Exception as exc:  # noqa: BLE001
                return RestartResult(False, False, elapsed(), 0,
                                     f"stop failed: {type(exc).__name__}: {exc}")
        try:
            self._start()
        except Exception as exc:  # noqa: BLE001
            return RestartResult(False, False, elapsed(), 0,
                                 f"start failed: {type(exc).__name__}: {exc}")

        if self._probe is None:
            return RestartResult(True, False, elapsed(), 0, "started; no probe configured")

        attempts = 0
        last_error = "health never reported"
        while True:
            attempts += 1
            try:
                payload = self._probe(self._endpoint)
                report = parse_health(payload, self._clock())
                if report.healthy:
                    return RestartResult(True, True, elapsed(), attempts, "healthy")
                last_error = f"status={report.status}"
            except Exception as exc:  # noqa: BLE001
                last_error = f"{type(exc).__name__}: {exc}"
            if elapsed() >= self._timeout:
                break
            self._sleep(self._poll)
        return RestartResult(True, False, elapsed(), attempts, f"health timeout: {last_error}")


def main() -> int:
    """Run the APEX2-081-R2 suite and print the pass token only on success."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_081_atlas_watchdog.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("APEX2_081_R2_ATLAS_WATCHDOG_OK: health watchdog & restart helper verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
