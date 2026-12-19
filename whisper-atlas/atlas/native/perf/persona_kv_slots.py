"""Persona-aware KV slot allocation with prefix reuse for roleplay sessions.

Slots preserve a persona's immutable prompt prefix while a released slot is idle.
An acquire for the same persona revision reuses that prefix; a changed revision
invalidates it. Full pools queue FIFO, and release hands the exact physical slot
to the oldest waiter. The module only manages slot metadata and accounting; the
native decode path owns the actual KV tensor storage.
"""
from __future__ import annotations

import argparse
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable


class PersonaKVError(ValueError):
    """Invalid persona identity, geometry, or slot transition."""


@dataclass(frozen=True)
class PersonaKVAssignment:
    session_id: str
    persona_id: str
    slot: int
    cache_hit: bool
    prefix_tokens: int
    tokens_used: int

    def to_dict(self) -> dict:
        return {"session_id": self.session_id, "persona_id": self.persona_id,
                "slot": self.slot, "cache_hit": self.cache_hit,
                "prefix_tokens": self.prefix_tokens, "tokens_used": self.tokens_used}


@dataclass
class _Slot:
    persona_id: str | None = None
    revision: str | None = None
    prefix_tokens: int = 0
    owner: str | None = None
    tokens_used: int = 0
    last_used: float = 0.0


@dataclass(frozen=True)
class _Waiter:
    session_id: str
    persona_id: str
    revision: str
    prefix_tokens: int
    initial_tokens: int


class PersonaKVSlotManager:
    """Fixed-capacity slot pool with persona revision affinity and FIFO waiters.

    ``bytes_per_token`` is normally ``2 * layers * kv_heads * head_dim *
    dtype_bytes`` (K and V). Passing model geometry computes this value and
    avoids callers duplicating KV memory arithmetic.
    """

    def __init__(self, capacity: int, max_tokens_per_slot: int,
                 bytes_per_token: int | None = None, *, n_layers: int | None = None,
                 n_kv_heads: int | None = None, head_dim: int | None = None,
                 dtype_bytes: int = 2, clock: Callable[[], float] = time.monotonic):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise PersonaKVError("capacity must be a positive integer")
        if isinstance(max_tokens_per_slot, bool) or not isinstance(max_tokens_per_slot, int) or max_tokens_per_slot < 1:
            raise PersonaKVError("max_tokens_per_slot must be a positive integer")
        geometry = (n_layers, n_kv_heads, head_dim)
        if any(value is not None for value in geometry):
            if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in geometry):
                raise PersonaKVError("n_layers, n_kv_heads, and head_dim must all be positive integers")
            if isinstance(dtype_bytes, bool) or not isinstance(dtype_bytes, int) or dtype_bytes < 1:
                raise PersonaKVError("dtype_bytes must be a positive integer")
            calculated = 2 * n_layers * n_kv_heads * head_dim * dtype_bytes
            if bytes_per_token is not None and bytes_per_token != calculated:
                raise PersonaKVError("bytes_per_token conflicts with the supplied KV geometry")
            bytes_per_token = calculated
        if isinstance(bytes_per_token, bool) or not isinstance(bytes_per_token, int) or bytes_per_token < 1:
            raise PersonaKVError("bytes_per_token or complete KV geometry is required")
        self.capacity = capacity
        self.max_tokens_per_slot = max_tokens_per_slot
        self.bytes_per_token = bytes_per_token
        self._clock = clock
        self._slots = [_Slot() for _ in range(capacity)]
        self._owner_slot: dict[str, int] = {}
        self._waiters: deque[_Waiter] = deque()
        self._waiting_ids: set[str] = set()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.promotions = 0

    @staticmethod
    def _identity(value: str, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise PersonaKVError(f"{name} must be a non-empty string")
        return value.strip()

    def _validate_counts(self, prefix_tokens: int, initial_tokens: int) -> None:
        for name, value in (("prefix_tokens", prefix_tokens), ("initial_tokens", initial_tokens)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PersonaKVError(f"{name} must be a non-negative integer")
            if value > self.max_tokens_per_slot:
                raise PersonaKVError(f"{name} exceeds slot token capacity {self.max_tokens_per_slot}")
        if prefix_tokens > initial_tokens:
            raise PersonaKVError("persona prefix cannot exceed the session's initial token count")

    def _choose_slot(self, persona_id: str, revision: str) -> int | None:
        idle = [i for i, slot in enumerate(self._slots) if slot.owner is None]
        if not idle:
            return None
        matching = [i for i in idle if self._slots[i].persona_id == persona_id
                    and self._slots[i].revision == revision]
        if matching:
            return min(matching, key=lambda i: self._slots[i].last_used)
        empty = [i for i in idle if self._slots[i].persona_id is None]
        if empty:
            return empty[0]
        return min(idle, key=lambda i: (self._slots[i].last_used, i))

    def _assign(self, slot_index: int, waiter: _Waiter) -> PersonaKVAssignment:
        slot = self._slots[slot_index]
        hit = slot.persona_id == waiter.persona_id and slot.revision == waiter.revision
        if hit:
            self.hits += 1
            # A cached prefix is part of the new prompt; use the actual supplied
            # prefix length to invalidate stale/shorter cache metadata safely.
            if slot.prefix_tokens != waiter.prefix_tokens:
                hit = False
                self.hits -= 1
        if not hit:
            if slot.persona_id is not None:
                self.evictions += 1
            self.misses += 1
            slot.persona_id = waiter.persona_id
            slot.revision = waiter.revision
            slot.prefix_tokens = waiter.prefix_tokens
        slot.owner = waiter.session_id
        slot.tokens_used = waiter.initial_tokens
        slot.last_used = self._clock()
        self._owner_slot[waiter.session_id] = slot_index
        return PersonaKVAssignment(waiter.session_id, waiter.persona_id, slot_index,
                                   hit, slot.prefix_tokens, slot.tokens_used)

    def acquire(self, session_id: str, persona_id: str, revision: str,
                prefix_tokens: int, initial_tokens: int | None = None) -> PersonaKVAssignment | None:
        """Acquire a persona-affine slot, or queue and return ``None`` if full."""
        session_id = self._identity(session_id, "session_id")
        persona_id = self._identity(persona_id, "persona_id")
        revision = self._identity(revision, "revision")
        initial_tokens = prefix_tokens if initial_tokens is None else initial_tokens
        self._validate_counts(prefix_tokens, initial_tokens)
        waiter = _Waiter(session_id, persona_id, revision, prefix_tokens, initial_tokens)
        with self._lock:
            if session_id in self._owner_slot or session_id in self._waiting_ids:
                raise PersonaKVError(f"session already registered: {session_id}")
            slot_index = self._choose_slot(persona_id, revision)
            if slot_index is None:
                self._waiters.append(waiter)
                self._waiting_ids.add(session_id)
                return None
            return self._assign(slot_index, waiter)

    def release(self, session_id: str) -> PersonaKVAssignment | None:
        """Release an active owner; retain its prefix and promote FIFO work."""
        session_id = self._identity(session_id, "session_id")
        with self._lock:
            if session_id not in self._owner_slot:
                raise PersonaKVError(f"session does not own a KV slot: {session_id!r}")
            slot_index = self._owner_slot.pop(session_id)
            slot = self._slots[slot_index]
            slot.owner = None
            slot.tokens_used = slot.prefix_tokens  # keep only the reusable prompt prefix
            slot.last_used = self._clock()
            if not self._waiters:
                return None
            waiter = self._waiters.popleft()
            self._waiting_ids.remove(waiter.session_id)
            self.promotions += 1
            return self._assign(slot_index, waiter)

    def cancel_waiting(self, session_id: str) -> bool:
        """Remove a queued session without disturbing other FIFO order."""
        session_id = self._identity(session_id, "session_id")
        with self._lock:
            if session_id not in self._waiting_ids:
                return False
            self._waiters = deque(w for w in self._waiters if w.session_id != session_id)
            self._waiting_ids.remove(session_id)
            return True

    def append_tokens(self, session_id: str, count: int) -> int:
        session_id = self._identity(session_id, "session_id")
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise PersonaKVError("count must be a non-negative integer")
        with self._lock:
            if session_id not in self._owner_slot:
                raise PersonaKVError(f"session owns no KV slot: {session_id!r}")
            slot = self._slots[self._owner_slot[session_id]]
            total = slot.tokens_used + count
            if total > self.max_tokens_per_slot:
                raise PersonaKVError(f"token growth exceeds slot capacity {self.max_tokens_per_slot}")
            slot.tokens_used = total
            return total

    def tokens_used(self, session_id: str) -> int:
        session_id = self._identity(session_id, "session_id")
        with self._lock:
            if session_id not in self._owner_slot:
                raise PersonaKVError(f"session owns no KV slot: {session_id!r}")
            return self._slots[self._owner_slot[session_id]].tokens_used

    def slot_for(self, session_id: str) -> int | None:
        with self._lock:
            return self._owner_slot.get(session_id)

    def persona_for(self, slot_index: int) -> tuple[str | None, str | None]:
        with self._lock:
            if isinstance(slot_index, bool) or not isinstance(slot_index, int) or not 0 <= slot_index < self.capacity:
                raise PersonaKVError("slot index out of range")
            slot = self._slots[slot_index]
            return slot.persona_id, slot.revision

    def waiting(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(waiter.session_id for waiter in self._waiters)

    def active(self) -> tuple[PersonaKVAssignment, ...]:
        with self._lock:
            return tuple(PersonaKVAssignment(slot.owner, slot.persona_id or "", i, False,
                                             slot.prefix_tokens, slot.tokens_used)
                         for i, slot in enumerate(self._slots) if slot.owner is not None)

    def used_bytes(self) -> int:
        """Bytes occupied by active sequences and retained persona prefixes."""
        with self._lock:
            return sum(slot.tokens_used for slot in self._slots if slot.persona_id is not None) * self.bytes_per_token

    def active_bytes(self) -> int:
        with self._lock:
            return sum(slot.tokens_used for slot in self._slots if slot.owner is not None) * self.bytes_per_token

    def capacity_bytes(self) -> int:
        return self.capacity * self.max_tokens_per_slot * self.bytes_per_token

    def stats(self) -> dict:
        with self._lock:
            return {"capacity": self.capacity, "active": len(self._owner_slot),
                    "waiting": len(self._waiters), "free_slots": sum(s.owner is None for s in self._slots),
                    "hits": self.hits, "misses": self.misses, "evictions": self.evictions,
                    "promotions": self.promotions, "active_bytes": self.active_bytes(),
                    "retained_bytes": self.used_bytes(), "capacity_bytes": self.capacity_bytes()}


def _self_test() -> None:
    manager = PersonaKVSlotManager(2, 32, n_layers=2, n_kv_heads=4, head_dim=8, dtype_bytes=2)
    assert manager.bytes_per_token == 256
    a = manager.acquire("realm-1", "npc:guide", "rev-a", 8, 10)
    b = manager.acquire("realm-2", "npc:merchant", "rev-a", 6, 7)
    assert a and b and a.slot != b.slot and not a.cache_hit
    assert manager.append_tokens("realm-1", 5) == 15
    assert manager.active_bytes() == (15 + 7) * 256
    assert manager.acquire("realm-3", "npc:guide", "rev-a", 8, 8) is None
    promoted = manager.release("realm-1")
    assert promoted and promoted.session_id == "realm-3" and promoted.cache_hit
    assert manager.release("realm-3") is None
    assert manager.release("realm-2") is None
    changed = manager.acquire("realm-4", "npc:guide", "rev-b", 9, 9)
    assert changed and not changed.cache_hit and changed.slot == a.slot
    print("ATLAS3_124_R2_OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stats", action="store_true", help="run the built-in deterministic lifecycle check")
    args = parser.parse_args()
    _self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
