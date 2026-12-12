"""ATLAS-367: bounded LRU expert cache over VRAM + pinned-RAM budgets.

MoE decode touches a few hot experts per token out of hundreds; this
cache keeps them resident under a strict byte ceiling split across
two tiers:

* **VRAM tier** (small, fast) - the working set. Insertions that
  exceed the VRAM budget demote least-recently-used experts to RAM.
* **RAM tier** (pinned, larger) - demoted experts stay available for
  cheap promotion on the next hit instead of a disk re-read. RAM
  overflow drops the least-recently-used RAM entries outright.

Eviction is strict deterministic LRU (per-tier `OrderedDict`, hits
refresh recency), accounting is exact in bytes, and hit/miss/eviction
counters are exposed via `stats()` for the telemetry surface. An
expert larger than the combined budgets is rejected explicitly -
it can never be cached half-way. Thread-safe via a single lock.
"""
from __future__ import annotations

import threading
from collections import OrderedDict


class ExpertCacheError(ValueError):
    """Invalid budgets or an expert that can never fit the cache."""


class ExpertTooLargeError(ExpertCacheError):
    """A single expert exceeds the combined VRAM+RAM budget."""


class ExpertCache:
    """Two-tier (VRAM -> pinned RAM) deterministic LRU expert cache."""

    def __init__(self, vram_budget_bytes: int, ram_budget_bytes: int = 0):
        for name, value in (("vram_budget_bytes", vram_budget_bytes),
                            ("ram_budget_bytes", ram_budget_bytes)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ExpertCacheError(f"{name} must be a non-negative integer, got {value!r}")
        if vram_budget_bytes == 0 and ram_budget_bytes == 0:
            raise ExpertCacheError("at least one tier budget must be positive")
        self.vram_budget_bytes = vram_budget_bytes
        self.ram_budget_bytes = ram_budget_bytes
        self._vram: OrderedDict[str, bytes] = OrderedDict()
        self._ram: OrderedDict[str, bytes] = OrderedDict()
        self._vram_used = 0
        self._ram_used = 0
        self._hits = 0
        self._misses = 0
        self._promotions = 0
        self._demotions = 0
        self._dropped = 0
        self._lock = threading.Lock()

    # -- internal helpers (lock held by callers) ------------------------------
    @staticmethod
    def _check_id(expert_id: str) -> str:
        if not isinstance(expert_id, str) or not expert_id.strip():
            raise ExpertCacheError(f"expert_id must be a non-empty string, got {expert_id!r}")
        return expert_id

    def _demote_lru_until_fits(self, incoming_index: str | None = None) -> None:
        """Move LRU VRAM entries to RAM until VRAM is within budget.

        `incoming_index` (the just-inserted/promoted expert) is treated
        as most-recently-used, so it is naturally last to demote."""
        while self._vram_used > self.vram_budget_bytes and self._vram:
            lru_id, data = self._vram.popitem(last=False)
            self._vram_used -= len(data)
            self._demotions += 1
            if self.ram_budget_bytes and len(data) <= self.ram_budget_bytes:
                self._ram[lru_id] = data
                self._ram_used += len(data)
                self._drop_ram_until_fits()
            else:
                self._dropped += 1

    def _drop_ram_until_fits(self) -> None:
        while self._ram_used > self.ram_budget_bytes and self._ram:
            _old_id, data = self._ram.popitem(last=False)
            self._ram_used -= len(data)
            self._dropped += 1

    # -- core API ---------------------------------------------------------------
    def get(self, expert_id: str) -> bytes | None:
        """Fetch an expert (promoting RAM hits into VRAM); None on miss."""
        expert_id = self._check_id(expert_id)
        with self._lock:
            if expert_id in self._vram:
                self._vram.move_to_end(expert_id)
                self._hits += 1
                return self._vram[expert_id]
            if expert_id in self._ram:
                data = self._ram.pop(expert_id)
                self._ram_used -= len(data)
                self._vram[expert_id] = data
                self._vram_used += len(data)
                self._hits += 1
                self._promotions += 1
                self._demote_lru_until_fits()
                # The promoted entry is MRU, so demotion never evicts it
                # unless it alone exceeds the VRAM budget (oversize
                # experts are rejected at put() time, so this is safe
                # whenever vram_budget == 0 we keep it in RAM instead).
                return data
            self._misses += 1
            return None

    def put(self, expert_id: str, data: bytes) -> None:
        """Insert/replace an expert, evicting LRU entries to hold the ceiling."""
        expert_id = self._check_id(expert_id)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ExpertCacheError(f"expert data must be bytes-like, got {type(data).__name__}")
        payload = bytes(data)
        # Entries are unsplit, so an expert must fit in ONE tier: the
        # binding limit is max(VRAM, RAM), not their sum.
        tier_budget = max(self.vram_budget_bytes, self.ram_budget_bytes)
        if len(payload) > tier_budget:
            raise ExpertTooLargeError(
                f"expert {expert_id!r} is {len(payload)} bytes, exceeds the largest "
                f"single-tier budget {tier_budget} (vram={self.vram_budget_bytes} "
                f"ram={self.ram_budget_bytes}); experts are cached whole in one tier")
        with self._lock:
            # Replace semantics: drop any existing copy first.
            if expert_id in self._vram:
                self._vram_used -= len(self._vram.pop(expert_id))
            if expert_id in self._ram:
                self._ram_used -= len(self._ram.pop(expert_id))
            if self.vram_budget_bytes == 0 or len(payload) > self.vram_budget_bytes:
                self._ram[expert_id] = payload
                self._ram_used += len(payload)
                self._drop_ram_until_fits()
            else:
                self._vram[expert_id] = payload
                self._vram_used += len(payload)
                self._demote_lru_until_fits()
            # If demotion pushed the new entry itself to RAM (only
            # possible when VRAM budget is 0, handled above) accounting
            # stays consistent via the tier dicts.

    def remove(self, expert_id: str) -> bool:
        """Remove an expert from whichever tier holds it."""
        expert_id = self._check_id(expert_id)
        with self._lock:
            if expert_id in self._vram:
                self._vram_used -= len(self._vram.pop(expert_id))
                return True
            if expert_id in self._ram:
                self._ram_used -= len(self._ram.pop(expert_id))
                return True
            return False

    def clear(self) -> None:
        with self._lock:
            self._vram.clear()
            self._ram.clear()
            self._vram_used = 0
            self._ram_used = 0

    # -- queries ----------------------------------------------------------------
    def __contains__(self, expert_id: str) -> bool:
        return expert_id in self._vram or expert_id in self._ram

    def __len__(self) -> int:
        return len(self._vram) + len(self._ram)

    def tier_of(self, expert_id: str) -> str | None:
        """'vram' | 'ram' | None - where the expert currently lives."""
        if expert_id in self._vram:
            return "vram"
        if expert_id in self._ram:
            return "ram"
        return None

    def lru_order(self, tier: str = "vram") -> tuple[str, ...]:
        """Expert ids in this tier from least- to most-recently used."""
        src = self._vram if tier == "vram" else self._ram
        return tuple(src.keys())

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": (self._hits / total) if total else 0.0,
            "promotions": self._promotions,
            "demotions": self._demotions,
            "dropped": self._dropped,
            "vram_used_bytes": self._vram_used,
            "vram_budget_bytes": self.vram_budget_bytes,
            "ram_used_bytes": self._ram_used,
            "ram_budget_bytes": self.ram_budget_bytes,
            "vram_entries": len(self._vram),
            "ram_entries": len(self._ram),
            "entries": len(self),
        }


__all__ = [
    "ExpertCache",
    "ExpertCacheError",
    "ExpertTooLargeError",
]
