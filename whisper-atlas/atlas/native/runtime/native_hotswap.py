"""Zero-restart native model hot-swap with clean VRAM release (ATLAS3-070-R2).

``NativeHotSwap`` owns one active GPU-resident model slot. A replacement model
loads while the current model keeps serving in-flight and new requests; when
the loader finishes, the active pointer changes atomically. Requests that
started on the old model keep it alive until their lease is released, then its
VRAM blocks are freed exactly once (deferred release). No process restart and
no GPU device teardown happen at any point.

Loading is transactional:
    checkpoint = allocator.checkpoint()
    loader(label, allocator) -> NativeModel(label, payload, blocks)
If the loader raises, returns a non-NativeModel, returns a label mismatch, or
the allocator runs out of VRAM, every block allocated since the checkpoint is
rolled back and the old model stays active, so VRAM never leaks on failure.

The default ``SimulatedVramAllocator`` models a fixed VRAM budget with
block-level accounting (alloc/free/peak/checkpoint/rollback/live_blocks).
``verify_clean()`` / ``assert_clean()`` cross-check the allocator's live blocks
against the active model to prove no leaked VRAM remains.
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

ERR_NO_ACTIVE = "no_active_model"
ERR_BUSY = "busy"
ERR_INVALID = "invalid"
ERR_VRAM_LEAK = "vram_leak"


class HotSwapError(ValueError):
    """Domain error with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class VramExhausted(RuntimeError):
    """Raised by the allocator when an allocation would exceed VRAM capacity."""


@dataclass(frozen=True)
class VramBlock:
    block_id: int
    nbytes: int
    tag: str = ""
    label: str = ""


@dataclass(frozen=True)
class NativeModel:
    label: str
    payload: Any
    blocks: Tuple[VramBlock, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise HotSwapError(ERR_INVALID, "model label must be a non-empty string")
        object.__setattr__(self, "blocks", tuple(self.blocks))

    @property
    def vram_bytes(self) -> int:
        return sum(int(b.nbytes) for b in self.blocks)


class SimulatedVramAllocator:
    """Thread-safe block allocator modelling a fixed VRAM budget."""

    def __init__(self, capacity_bytes: int) -> None:
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes < 1:
            raise HotSwapError(ERR_INVALID, "capacity_bytes must be a positive integer")
        self.capacity_bytes = capacity_bytes
        self._lock = threading.Lock()
        self._live: Dict[int, VramBlock] = {}
        self._used = 0
        self._peak = 0
        self._next_id = 1
        self._total_allocated = 0
        self._total_freed = 0

    def alloc(self, nbytes: int, tag: str = "", label: str = "") -> VramBlock:
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 1:
            raise HotSwapError(ERR_INVALID, "allocation size must be a positive integer")
        with self._lock:
            if self._used + nbytes > self.capacity_bytes:
                raise VramExhausted(
                    f"VRAM exhausted: used={self._used} request={nbytes} "
                    f"capacity={self.capacity_bytes}"
                )
            block = VramBlock(block_id=self._next_id, nbytes=nbytes, tag=tag, label=label)
            self._next_id += 1
            self._live[block.block_id] = block
            self._used += nbytes
            self._total_allocated += nbytes
            self._peak = max(self._peak, self._used)
            return block

    def free(self, block: VramBlock) -> None:
        if not isinstance(block, VramBlock):
            raise HotSwapError(ERR_INVALID, "free expects a VramBlock")
        with self._lock:
            existing = self._live.pop(block.block_id, None)
            if existing is None:
                raise HotSwapError(ERR_INVALID, f"block {block.block_id} is not live (double free?)")
            self._used -= existing.nbytes
            self._total_freed += existing.nbytes

    def checkpoint(self) -> int:
        with self._lock:
            return self._next_id

    def rollback(self, checkpoint: int) -> Tuple[int, int]:
        """Free every block created at or after ``checkpoint``. Returns (count, bytes)."""
        freed_count = 0
        freed_bytes = 0
        with self._lock:
            ids = [bid for bid in self._live if bid >= checkpoint]
            for bid in ids:
                block = self._live.pop(bid)
                self._used -= block.nbytes
                self._total_freed += block.nbytes
                freed_count += 1
                freed_bytes += block.nbytes
        return freed_count, freed_bytes

    def live_blocks(self) -> List[VramBlock]:
        with self._lock:
            return list(self._live.values())

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "capacity_bytes": self.capacity_bytes,
                "used_bytes": self._used,
                "peak_bytes": self._peak,
                "live_blocks": len(self._live),
                "total_allocated": self._total_allocated,
                "total_freed": self._total_freed,
            }

    def is_clean(self) -> bool:
        with self._lock:
            return not self._live and self._used == 0


@dataclass(frozen=True)
class SwapOutcome:
    label: str
    success: bool
    active_label_after: Optional[str]
    loaded_bytes: int = 0
    freed_bytes: int = 0
    rolled_back_bytes: int = 0
    error: Optional[str] = None
    duration_s: float = 0.0


@dataclass
class _Slot:
    model: NativeModel
    refs: int = 0
    retired: bool = False
    freed: bool = False


Loader = Callable[[str, Any], NativeModel]


class NativeHotSwap:
    """Owns one active native model and swaps replacements without restarting."""

    def __init__(self, allocator: Any, clock: Callable[[], float] = time.monotonic) -> None:
        for method in ("alloc", "free", "checkpoint", "rollback", "live_blocks"):
            if not callable(getattr(allocator, method, None)):
                raise HotSwapError(ERR_INVALID, f"allocator is missing {method}()")
        self._allocator = allocator
        self._clock = clock
        self._lock = threading.RLock()
        self._active: Optional[_Slot] = None
        self._swapping = False
        self._history: List[SwapOutcome] = []
        self._release_errors: List[str] = []
        self._swaps_ok = 0
        self._swaps_failed = 0
        self._freed_bytes = 0
        self._loaded_bytes = 0
        self._in_flight = 0

    # ---- inspection -----------------------------------------------------

    @property
    def active_model(self) -> Optional[NativeModel]:
        with self._lock:
            return self._active.model if self._active is not None else None

    @property
    def active_label(self) -> Optional[str]:
        model = self.active_model
        return model.label if model is not None else None

    @property
    def is_swapping(self) -> bool:
        with self._lock:
            return self._swapping

    @property
    def phase(self) -> str:
        with self._lock:
            if self._swapping:
                return "loading"
            return "serving" if self._active is not None else "empty"

    @property
    def history(self) -> List[SwapOutcome]:
        with self._lock:
            return list(self._history)

    @property
    def release_errors(self) -> List[str]:
        with self._lock:
            return list(self._release_errors)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "swaps_ok": self._swaps_ok,
                "swaps_failed": self._swaps_failed,
                "loaded_bytes": self._loaded_bytes,
                "freed_bytes": self._freed_bytes,
                "in_flight_requests": self._in_flight,
                "active_vram_bytes": self._active.model.vram_bytes if self._active else 0,
            }

    # ---- loading & swapping ---------------------------------------------

    def load_initial(self, label: str, loader: Loader) -> NativeModel:
        """Load the first model into an empty manager."""
        self._validate_load_args(label, loader)
        with self._lock:
            if self._active is not None:
                raise HotSwapError(ERR_BUSY, "a model is already active; use hot_swap()")
            if self._swapping:
                raise HotSwapError(ERR_BUSY, "a swap is already in progress")
            self._swapping = True

        checkpoint = self._allocator.checkpoint()
        try:
            model = loader(label, self._allocator)
            self._validate_loaded(label, model)
        except Exception as exc:  # noqa: BLE001 - any load fault rolls back
            _, rolled = self._allocator.rollback(checkpoint)
            with self._lock:
                self._swapping = False
                self._swaps_failed += 1
                self._history.append(SwapOutcome(
                    label=label, success=False, active_label_after=None,
                    rolled_back_bytes=rolled, error=f"{type(exc).__name__}: {exc}",
                ))
            raise HotSwapError(ERR_INVALID, f"initial load failed: {type(exc).__name__}: {exc}") from exc

        with self._lock:
            self._active = _Slot(model=model)
            self._swapping = False
            self._swaps_ok += 1
            self._loaded_bytes += model.vram_bytes
            self._history.append(SwapOutcome(
                label=label, success=True, active_label_after=label,
                loaded_bytes=model.vram_bytes,
            ))
        return model

    def hot_swap(self, label: str, loader: Loader) -> SwapOutcome:
        """Load ``loader(label, allocator)`` and atomically make it active."""
        self._validate_load_args(label, loader)
        started = self._clock()
        with self._lock:
            if self._swapping:
                raise HotSwapError(ERR_BUSY, "another swap is already in progress")
            if self._active is None:
                raise HotSwapError(ERR_NO_ACTIVE, "no active model to hot-swap from")
            self._swapping = True

        checkpoint = self._allocator.checkpoint()
        try:
            model = loader(label, self._allocator)
            self._validate_loaded(label, model)
        except Exception as exc:  # noqa: BLE001 - any load fault rolls back
            _, rolled = self._allocator.rollback(checkpoint)
            duration = max(0.0, self._clock() - started)
            with self._lock:
                self._swapping = False
                self._swaps_failed += 1
                outcome = SwapOutcome(
                    label=label,
                    success=False,
                    active_label_after=self._active.model.label if self._active else None,
                    rolled_back_bytes=rolled,
                    error=f"{type(exc).__name__}: {exc}",
                    duration_s=duration,
                )
                self._history.append(outcome)
            return outcome

        old_slot: Optional[_Slot] = None
        old_to_release: Optional[_Slot] = None
        with self._lock:
            old_slot = self._active
            self._active = _Slot(model=model)
            if old_slot is not None:
                old_slot.retired = True
                if old_slot.refs == 0 and not old_slot.freed:
                    old_slot.freed = True
                    old_to_release = old_slot
            self._swapping = False
            self._swaps_ok += 1
            self._loaded_bytes += model.vram_bytes

        freed = 0
        if old_to_release is not None:
            freed = self._release_slot(old_to_release)
        duration = max(0.0, self._clock() - started)
        outcome = SwapOutcome(
            label=label,
            success=True,
            active_label_after=label,
            loaded_bytes=model.vram_bytes,
            freed_bytes=freed,
            duration_s=duration,
        )
        with self._lock:
            self._history.append(outcome)
        return outcome

    def _validate_load_args(self, label: str, loader: Loader) -> None:
        if not isinstance(label, str) or not label.strip():
            raise HotSwapError(ERR_INVALID, "label must be a non-empty string")
        if not callable(loader):
            raise HotSwapError(ERR_INVALID, "loader must be callable")

    @staticmethod
    def _validate_loaded(label: str, model: Any) -> None:
        if not isinstance(model, NativeModel):
            raise TypeError(f"loader returned {type(model).__name__}, expected NativeModel")
        if model.label != label:
            raise HotSwapError(ERR_INVALID, f"loader returned label {model.label!r}, expected {label!r}")

    # ---- request leases -------------------------------------------------

    @contextmanager
    def acquire(self) -> Iterator[Any]:
        """Borrow the active model's payload for one request."""
        with self._lock:
            slot = self._active
            if slot is None:
                raise HotSwapError(ERR_NO_ACTIVE, "no active model loaded")
            slot.refs += 1
            self._in_flight += 1
            payload = slot.model.payload
        try:
            yield payload
        finally:
            to_release: Optional[_Slot] = None
            with self._lock:
                slot.refs -= 1
                self._in_flight -= 1
                if slot.retired and slot.refs == 0 and not slot.freed:
                    slot.freed = True
                    to_release = slot
            if to_release is not None:
                self._release_slot(to_release)

    def _release_slot(self, slot: _Slot) -> int:
        freed = 0
        for block in slot.model.blocks:
            try:
                self._allocator.free(block)
                freed += block.nbytes
            except Exception as exc:  # noqa: BLE001 - record, keep releasing others
                with self._lock:
                    self._release_errors.append(f"{slot.model.label}: {type(exc).__name__}: {exc}")
        with self._lock:
            self._freed_bytes += freed
        return freed

    # ---- shutdown & verification ----------------------------------------

    def shutdown(self) -> int:
        """Retire the active model; free its VRAM now or when leases drain."""
        with self._lock:
            slot = self._active
            self._active = None
            if slot is None:
                return 0
            slot.retired = True
            if slot.refs > 0 or slot.freed:
                return 0
            slot.freed = True
        return self._release_slot(slot)

    def verify_clean(self) -> Dict[str, int]:
        """Compare allocator live blocks against the active model's blocks."""
        live = self._allocator.live_blocks()
        live_bytes = sum(b.nbytes for b in live)
        with self._lock:
            active_bytes = self._active.model.vram_bytes if self._active else 0
            active_ids = {b.block_id for b in self._active.model.blocks} if self._active else set()
        leaked_blocks = sum(1 for b in live if b.block_id not in active_ids)
        return {
            "live_blocks": len(live),
            "live_bytes": live_bytes,
            "active_vram_bytes": active_bytes,
            "leaked_blocks": leaked_blocks,
            "leaked_bytes": live_bytes - active_bytes,
        }

    def assert_clean(self) -> None:
        report = self.verify_clean()
        if report["leaked_bytes"] != 0 or report["leaked_blocks"] != 0:
            raise HotSwapError(
                ERR_VRAM_LEAK,
                f"VRAM leak: {report['leaked_blocks']} blocks / {report['leaked_bytes']} bytes",
            )


def main() -> int:
    """Run the ATLAS3-070-R2 suite and print the pass token only on success."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    suite = root / "tests" / "test_atlas3_070_native_hotswap.py"
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", str(suite)],
                         capture_output=True, text=True)
    print(res.stdout[-800:])
    if res.returncode != 0:
        print(res.stderr[-800:], file=sys.stderr)
        return 1
    print("ATLAS3_070_R2_NATIVE_HOTSWAP_OK: zero-restart hot-swap & clean VRAM release verified")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
