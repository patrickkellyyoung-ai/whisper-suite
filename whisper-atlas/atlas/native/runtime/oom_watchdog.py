"""GPU memory-pressure watchdog and graceful OOM recovery (ATLAS3-078).

``MemoryWatchdog`` classifies free-memory readings into three levels:

* ``OK``       free fraction >= ``warn_below``
* ``WARN``     ``critical_below`` <= free fraction < ``warn_below``
* ``CRITICAL`` free fraction < ``critical_below``

On entering CRITICAL it calls the registered shedders in order (for example:
evict KV snapshots, drop a cache tier) until the reading recovers or the
shedders run out. A cooldown stops repeated shedding on every poll.

``run_with_recovery`` runs a callable. If it raises an out-of-memory error, it
sheds memory and retries, up to ``max_retries`` times. Any other exception
propagates unchanged, and it never swallows an error it cannot recover from.

Memory readings come from an injected ``reader() -> (free, total)``. The
default reader uses ``torch.cuda.mem_get_info`` on a real device. The clock is
injected too, so the cooldown is testable without sleeping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

OK = "OK"
WARN = "WARN"
CRITICAL = "CRITICAL"

Reader = Callable[[], tuple[int, int]]
Shedder = Callable[[], int]   # returns bytes it freed (best effort)


class WatchdogError(RuntimeError):
    """Raised when memory cannot be recovered."""


def is_oom(exc: BaseException) -> bool:
    """True for CUDA/torch out-of-memory errors."""
    if type(exc).__name__ in ("OutOfMemoryError",):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


@dataclass
class MemoryWatchdog:
    reader: Reader
    warn_below: float = 0.15
    critical_below: float = 0.05
    cooldown_s: float = 5.0
    clock: Callable[[], float] = lambda: 0.0
    shedders: list[Shedder] = field(default_factory=list)
    shed_log: list[dict] = field(default_factory=list)
    _last_shed_at: float | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.critical_below < self.warn_below <= 1.0:
            raise WatchdogError("need 0 <= critical_below < warn_below <= 1")
        if self.cooldown_s < 0:
            raise WatchdogError("cooldown_s must be non-negative")

    def add_shedder(self, fn: Shedder) -> None:
        self.shedders.append(fn)

    def fraction_free(self) -> float:
        free, total = self.reader()
        if total <= 0:
            raise WatchdogError("total memory must be positive")
        if free < 0 or free > total:
            raise WatchdogError("free memory outside [0, total]")
        return free / total

    def level(self, frac: float | None = None) -> str:
        f = self.fraction_free() if frac is None else frac
        if f < self.critical_below:
            return CRITICAL
        if f < self.warn_below:
            return WARN
        return OK

    def poll(self) -> dict:
        """Read memory, shed if critical and off cooldown, and report the result."""
        frac = self.fraction_free()
        lvl = self.level(frac)
        freed = 0
        now = self.clock()
        cooling = self._last_shed_at is not None and (now - self._last_shed_at) < self.cooldown_s
        if lvl == CRITICAL and not cooling:
            freed = self._shed()
            self._last_shed_at = now
        return {"level": lvl, "fraction_free": frac, "freed_bytes": freed, "cooling": cooling}

    def _shed(self) -> int:
        total_freed = 0
        for fn in self.shedders:
            got = int(fn() or 0)
            total_freed += got
            self.shed_log.append({"shedder": getattr(fn, "__name__", "fn"), "freed": got})
            if self.fraction_free() >= self.critical_below:
                break
        return total_freed


def run_with_recovery(fn: Callable[[], object], watchdog: MemoryWatchdog,
                      max_retries: int = 2) -> object:
    """Run ``fn``. On OOM, shed memory and retry up to ``max_retries`` times."""
    if max_retries < 0:
        raise WatchdogError("max_retries must be non-negative")
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below unless OOM
            if not is_oom(exc):
                raise
            if attempt >= max_retries:
                raise WatchdogError(f"out of memory after {attempt} retries") from exc
            attempt += 1
            watchdog._last_shed_at = None   # an OOM is a reason to shed now
            watchdog._shed()


def torch_reader(device: int = 0) -> Reader:
    """Reader backed by the real CUDA device."""
    import torch  # noqa: PLC0415

    def read() -> tuple[int, int]:
        free, total = torch.cuda.mem_get_info(device)
        return int(free), int(total)

    return read
