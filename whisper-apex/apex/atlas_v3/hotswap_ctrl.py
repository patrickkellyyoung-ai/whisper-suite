"""Zero-restart ATLAS hot-swap controller with progress feedback (APEX2-067-R2).

HotSwapController holds one active model slot. A replacement loads in the
background while the current model keeps serving. Once the new model is
ready, the active pointer changes atomically. Requests that began on the old
model finish on it. The old model is released when its last request ends.

Lifecycle of a swap:
    idle -> loading (progress 0.0..1.0 reported) -> ready -> swapped
    loading failure -> rolled back (the old model stays active, error recorded)

Progress callbacks receive (fraction, phase). Fractions never decrease and
end at 1.0 on success. A failed load reports the last fraction it reached.
Only one swap may be in progress at a time.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

Progress = Callable[[float, str], None]
Loader = Callable[[Progress], Any]

PHASE_IDLE = "idle"
PHASE_LOADING = "loading"
PHASE_SWAPPED = "swapped"
PHASE_ROLLED_BACK = "rolled_back"


class HotSwapError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


@dataclass
class _Slot:
    model: Any
    label: str
    refs: int = 0
    retired: bool = False


@dataclass
class SwapRecord:
    label: str
    outcome: str
    progress_trail: List[float] = field(default_factory=list)
    error: Optional[str] = None


class HotSwapController:
    def __init__(self, initial_model: Any = None, initial_label: str = "none"):
        self._lock = threading.Lock()
        self._active: Optional[_Slot] = (
            _Slot(model=initial_model, label=initial_label) if initial_model is not None else None
        )
        self._swap_in_progress = False
        self._phase = PHASE_IDLE
        self._last_progress = 0.0
        self._history: List[SwapRecord] = []
        self._released: List[str] = []

    # ---- reading --------------------------------------------------------

    @property
    def active_label(self) -> Optional[str]:
        with self._lock:
            return self._active.label if self._active else None

    @property
    def phase(self) -> str:
        with self._lock:
            return self._phase

    @property
    def history(self) -> List[SwapRecord]:
        with self._lock:
            return list(self._history)

    @property
    def released_labels(self) -> List[str]:
        with self._lock:
            return list(self._released)

    @contextmanager
    def acquire(self) -> Iterator[Any]:
        """Borrow the active model for one request. The slot is held until the block ends."""
        with self._lock:
            slot = self._active
            if slot is None:
                raise HotSwapError("no_active_model", "nothing is loaded yet")
            slot.refs += 1
        try:
            yield slot.model
        finally:
            with self._lock:
                slot.refs -= 1
                self._release_if_done(slot)

    def _release_if_done(self, slot: _Slot) -> None:
        if slot.retired and slot.refs == 0:
            slot.model = None
            self._released.append(slot.label)

    # ---- swapping --------------------------------------------------------

    def swap(self, label: str, loader: Loader, progress: Optional[Progress] = None) -> SwapRecord:
        """Load a replacement, then switch to it. Returns the record for this attempt."""
        with self._lock:
            if self._swap_in_progress:
                raise HotSwapError("swap_busy", "another swap is already in progress")
            self._swap_in_progress = True
            self._phase = PHASE_LOADING
            self._last_progress = 0.0

        trail: List[float] = []

        def report(fraction: float, phase: str) -> None:
            if not (0.0 <= fraction <= 1.0):
                raise HotSwapError("bad_progress", f"progress {fraction} outside [0, 1]")
            with self._lock:
                if fraction < self._last_progress:
                    fraction = self._last_progress
                self._last_progress = fraction
            trail.append(fraction)
            if progress is not None:
                progress(fraction, phase)

        try:
            report(0.0, "start")
            new_model = loader(report)
            if new_model is None:
                raise HotSwapError("empty_model", "loader returned None")
            report(1.0, "ready")
        except Exception as exc:  # noqa: BLE001 - any loader failure rolls back
            with self._lock:
                self._swap_in_progress = False
                self._phase = PHASE_ROLLED_BACK
                record = SwapRecord(label=label, outcome=PHASE_ROLLED_BACK,
                                    progress_trail=trail, error=f"{type(exc).__name__}: {exc}")
                self._history.append(record)
            return record

        with self._lock:
            old = self._active
            self._active = _Slot(model=new_model, label=label)
            if old is not None:
                old.retired = True
                self._release_if_done(old)
            self._swap_in_progress = False
            self._phase = PHASE_SWAPPED
            record = SwapRecord(label=label, outcome=PHASE_SWAPPED, progress_trail=trail)
            self._history.append(record)
        return record


def main() -> int:
    """Run the APEX2-067-R2 suite and print the pass token only after pytest succeeds."""
    import subprocess
    import sys
    from pathlib import Path

    suite = Path(__file__).resolve().parents[2] / "tests" / "test_apex2_067_hotswap.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-600:])
    if res.returncode != 0:
        print(res.stderr[-600:], file=sys.stderr)
        return 1
    print("APEX2-067-R2 PASS: zero-restart hot-swap with progress feedback verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
