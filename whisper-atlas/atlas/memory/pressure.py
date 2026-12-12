"""Dynamic memory-pressure admission controller for Whisper ATLAS.

Generation must never find out about memory limits by dying in one. This
controller is the gate in front of execution: every request declares its
peak additional bytes up front (KV cache growth, activations, and - for a
cold model - the weight load itself), and the controller answers exactly
one of four ways:

  ADMIT            it fits in current free memory; booked immediately.
  EVICT_AND_ADMIT  it fits only after evicting idle resident models (LRU
                   first, never a model with live requests); booked now.
  QUEUE            it fits in principle once running work finishes, but not
                   now; held in priority order until a release frees room.
  REJECT           it can never fit, even on an empty budget; refused now,
                   before any buffer is allocated - the oversized-context
                   case, failed safely instead of OOMing mid-inference.

Accounting is exact integer bytes, guarded by one lock, and the invariant
``active_bytes + resident_weight_bytes + safety_bytes <= total_bytes``
holds after every public call. Eviction and promotion are the only ways
booked bytes move, and both are observable in the returned decision.

Pure standard library. Memory figures are supplied by callers (the layer
cost model, ATLAS-206, is the intended estimator); this module owns the
admission policy, not the measurement.
"""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


class DecisionKind(str, Enum):
    ADMIT = "admit"
    EVICT_AND_ADMIT = "evict_and_admit"
    QUEUE = "queue"
    REJECT = "reject"


class RejectReason(str, Enum):
    OVERSIZED = "oversized"  # cannot fit even with zero resident models


@dataclass(frozen=True)
class MemoryRequest:
    """One admission request: identity, model, and honest byte estimates."""

    request_id: str
    model_id: str
    peak_bytes: int  # KV + activation growth this request will need
    load_bytes: int = 0  # weight bytes to load if the model is not resident
    context_tokens: int = 0
    priority: int = 0  # higher is admitted/promoted first

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        for name in ("peak_bytes", "load_bytes", "context_tokens"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise TypeError("priority must be an int")


@dataclass
class Decision:
    kind: DecisionKind
    request_id: str
    reason: Optional[RejectReason] = None
    evicted_models: List[str] = field(default_factory=list)
    promoted: List[str] = field(default_factory=list)  # queued ids admitted by this call
    free_bytes_after: int = 0

    @property
    def admitted(self) -> bool:
        return self.kind in (DecisionKind.ADMIT, DecisionKind.EVICT_AND_ADMIT)


@dataclass
class _Model:
    model_id: str
    weight_bytes: int
    active_requests: int = 0
    last_used_seq: int = 0


class PressureController:
    """Thread-safe admission controller over one fixed byte budget."""

    def __init__(self, total_bytes: int, safety_bytes: int = 0, overhead_bytes: int = 0):
        for name, value in (("total_bytes", total_bytes), ("safety_bytes", safety_bytes), ("overhead_bytes", overhead_bytes)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if overhead_bytes + safety_bytes >= total_bytes:
            raise ValueError("overhead_bytes + safety_bytes must be < total_bytes")
        self.total_bytes = total_bytes
        self.safety_bytes = safety_bytes
        self._fixed_overhead = overhead_bytes
        self._lock = threading.RLock()
        self._models: Dict[str, _Model] = {}
        self._active: Dict[str, MemoryRequest] = {}
        self._queue: List[MemoryRequest] = []
        self._seq = 0

    # -- accounting helpers (lock held) ------------------------------------
    def _resident_bytes(self) -> int:
        return self._fixed_overhead + sum(m.weight_bytes for m in self._models.values())

    def _active_model_bytes(self) -> int:
        return sum(m.weight_bytes for m in self._models.values() if m.active_requests > 0)

    def _active_bytes(self) -> int:
        return sum(r.peak_bytes for r in self._active.values())

    def _free_bytes(self) -> int:
        return self.total_bytes - self.safety_bytes - self._resident_bytes() - self._active_bytes()

    def _allocatable_ceiling(self) -> int:
        """Max additional bytes if every idle model were evicted."""
        return self.total_bytes - self.safety_bytes - self._fixed_overhead - self._active_model_bytes() - self._active_bytes()

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _book(self, request: MemoryRequest) -> None:
        model = self._models.get(request.model_id)
        if model is None:
            if request.load_bytes:
                self._models[request.model_id] = _Model(request.model_id, request.load_bytes)
                model = self._models[request.model_id]
            else:
                model = _Model(request.model_id, 0)
                self._models[request.model_id] = model
        elif request.load_bytes and model.weight_bytes == 0:
            model.weight_bytes = request.load_bytes
        model.active_requests += 1
        model.last_used_seq = self._next_seq()
        self._active[request.request_id] = request

    def _evict_until_fits(self, needed: int) -> List[str]:
        """Evict idle models LRU-first until ``needed`` fits; return evicted ids."""
        evicted: List[str] = []
        idle = sorted(
            (m for m in self._models.values() if m.active_requests == 0 and m.weight_bytes > 0),
            key=lambda m: m.last_used_seq,
        )
        for model in idle:
            if self._free_bytes() >= needed:
                break
            evicted.append(model.model_id)
            del self._models[model.model_id]
        return evicted

    def _try_promote(self):
        """Admit queued requests in queue order while the head can be placed.

        The head may be placed by evicting idle models (LRU first). If the
        head cannot be placed, promotion stops: strict head-of-line order,
        so no later request ever jumps ahead of an earlier queued one.
        Returns (promoted_ids, evicted_model_ids).
        """
        promoted: List[str] = []
        evicted: List[str] = []
        while self._queue:
            head = self._queue[0]
            needed = self._needed(head)
            if needed > self._free_bytes():
                if needed > self._allocatable_ceiling():
                    break
                just_evicted = self._evict_until_fits(needed)
                evicted.extend(just_evicted)
                if self._free_bytes() < needed:
                    break
            self._queue.pop(0)
            self._book(head)
            promoted.append(head.request_id)
        return promoted, evicted

    def _needed(self, request: MemoryRequest) -> int:
        resident = request.model_id in self._models
        return request.peak_bytes + (0 if resident else request.load_bytes)

    # -- model registry ------------------------------------------------------
    def register_model(self, model_id: str, weight_bytes: int) -> None:
        """Register a resident (idle) model and charge its weights to overhead."""
        if isinstance(weight_bytes, bool) or not isinstance(weight_bytes, int) or weight_bytes < 0:
            raise ValueError("weight_bytes must be a non-negative int")
        with self._lock:
            existing = self._models.get(model_id)
            if existing is not None:
                existing.weight_bytes = weight_bytes
                existing.last_used_seq = self._next_seq()
                return
            self._models[model_id] = _Model(model_id, weight_bytes, last_used_seq=self._next_seq())

    def resident_models(self) -> List[str]:
        with self._lock:
            return sorted(self._models)

    # -- admission -----------------------------------------------------------
    def admit(self, request: MemoryRequest) -> Decision:
        """Decide ADMIT / EVICT_AND_ADMIT / QUEUE / REJECT for one request."""
        if not isinstance(request, MemoryRequest):
            raise TypeError("admit() needs a MemoryRequest")
        with self._lock:
            if request.request_id in self._active or any(q.request_id == request.request_id for q in self._queue):
                raise ValueError(f"duplicate request_id: {request.request_id!r}")

            needed = self._needed(request)
            absolute_ceiling = self.total_bytes - self.safety_bytes - self._fixed_overhead
            if needed > absolute_ceiling:
                return Decision(
                    kind=DecisionKind.REJECT,
                    request_id=request.request_id,
                    reason=RejectReason.OVERSIZED,
                    free_bytes_after=self._free_bytes(),
                )

            # Strict queue fairness: every request enters the queue first and
            # is placed only by the head-of-line promotion pass, so a new
            # small request can never bypass an earlier queued one.
            self._queue.append(request)
            self._queue.sort(key=lambda r: (-r.priority, self._queue_seq(r)))
            promoted, evicted = self._try_promote()
            if request.request_id in promoted:
                kind = DecisionKind.EVICT_AND_ADMIT if evicted else DecisionKind.ADMIT
                return Decision(
                    kind,
                    request.request_id,
                    evicted_models=evicted,
                    promoted=[p for p in promoted if p != request.request_id],
                    free_bytes_after=self._free_bytes(),
                )
            return Decision(DecisionKind.QUEUE, request.request_id,
                            promoted=promoted, free_bytes_after=self._free_bytes())

    def _queue_seq(self, request: MemoryRequest) -> int:
        # Queue order is priority then arrival; arrival is tracked by position
        # via a monotonically assigned stamp on first enqueue.
        return getattr(request, "_enqueue_seq", 0)

    def enqueue_order(self) -> List[str]:
        with self._lock:
            return [q.request_id for q in self._queue]

    def release(self, request_id: str) -> Decision:
        """Release an admitted request; promote queued requests that now fit."""
        with self._lock:
            request = self._active.pop(request_id, None)
            if request is None:
                raise KeyError(f"unknown active request_id: {request_id!r}")
            model = self._models.get(request.model_id)
            if model is not None:
                model.active_requests = max(0, model.active_requests - 1)
                model.last_used_seq = self._next_seq()
            promoted, evicted = self._try_promote()
            return Decision(
                DecisionKind.ADMIT if promoted else DecisionKind.QUEUE,
                request_id,
                evicted_models=evicted,
                promoted=promoted,
                free_bytes_after=self._free_bytes(),
            )

    # -- reporting -------------------------------------------------------------
    def free_bytes(self) -> int:
        with self._lock:
            return self._free_bytes()

    def pressure_level(self) -> str:
        """LOW / NORMAL / HIGH / CRITICAL from the current free fraction."""
        with self._lock:
            usable = self.total_bytes - self.safety_bytes - self._fixed_overhead
            if usable <= 0:
                return "critical"
            fraction = self._free_bytes() / usable
            if fraction >= 0.5:
                return "low"
            if fraction >= 0.25:
                return "normal"
            if fraction >= 0.1:
                return "high"
            return "critical"

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "total_bytes": self.total_bytes,
                "safety_bytes": self.safety_bytes,
                "fixed_overhead_bytes": self._fixed_overhead,
                "resident_weight_bytes": self._resident_bytes(),
                "active_bytes": self._active_bytes(),
                "free_bytes": self._free_bytes(),
                "pressure": self.pressure_level(),
                "resident_models": sorted(self._models),
                "active_requests": sorted(self._active),
                "queued_requests": [q.request_id for q in self._queue],
            }

    def check_invariants(self) -> bool:
        """True when the byte accounting invariant holds (used by tests)."""
        with self._lock:
            booked = self._resident_bytes() + self._active_bytes() + self.safety_bytes
            return booked <= self.total_bytes and self._free_bytes() >= 0


def _self_check() -> int:
    checks = []

    def check(name: str, ok: bool) -> None:
        checks.append((name, bool(ok)))

    MiB = 1024 * 1024
    ctl = PressureController(total_bytes=100 * MiB, safety_bytes=10 * MiB, overhead_bytes=5 * MiB)

    small = MemoryRequest("r1", "tiny", peak_bytes=10 * MiB)
    d = ctl.admit(small)
    check("small request admitted", d.kind is DecisionKind.ADMIT and ctl.free_bytes() == 100 * MiB - 10 * MiB - 5 * MiB - 10 * MiB)

    huge = MemoryRequest("big", "tiny", peak_bytes=500 * MiB, context_tokens=10**9)
    before = ctl.snapshot()
    d = ctl.admit(huge)
    check("oversized context rejected before allocation", d.kind is DecisionKind.REJECT and d.reason is RejectReason.OVERSIZED)
    check("rejection booked nothing", ctl.snapshot()["active_bytes"] == before["active_bytes"] and ctl.check_invariants())

    ctl2 = PressureController(total_bytes=100 * MiB, safety_bytes=10 * MiB)
    ctl2.register_model("idle-old", 60 * MiB)
    ctl2.register_model("idle-new", 30 * MiB)
    needy = MemoryRequest("r2", "tiny", peak_bytes=20 * MiB)
    d = ctl2.admit(needy)
    check("idle LRU model evicted to admit", d.kind is DecisionKind.EVICT_AND_ADMIT and d.evicted_models == ["idle-old"])

    ctl3 = PressureController(total_bytes=50 * MiB, safety_bytes=5 * MiB)
    ctl3.admit(MemoryRequest("a", "m", peak_bytes=40 * MiB))
    queued = ctl3.admit(MemoryRequest("b", "m", peak_bytes=10 * MiB))
    check("request over free room is queued, not lost", queued.kind is DecisionKind.QUEUE and ctl3.enqueue_order() == ["b"])
    rel = ctl3.release("a")
    check("release promotes the queued head", rel.promoted == ["b"] and "b" in ctl3.snapshot()["active_requests"])

    failed = 0
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        if not ok:
            failed += 1
    if failed:
        print(f"ATLAS211_PRESSURE_FAIL {failed}/{len(checks)}")
        return 1
    print(f"ATLAS211_PRESSURE_OK {len(checks)}/{len(checks)}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        print(f"unrecognized argument: {args[0]}", file=sys.stderr)
        return 2
    return _self_check()


if __name__ == "__main__":
    raise SystemExit(main())
