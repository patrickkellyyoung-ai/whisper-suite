"""LRU + priority-pinned KV block eviction policy for swarm agents.

Pillar 4 of Whisper ATLAS v3.0 Zero-Wrapper: KV cache memory management, no llama.cpp.

A fixed pool of KV blocks is shared by owners (swarm agents or sessions). Each
owner holds a set of blocks, a priority (higher = more important) and an optional
pin. When an allocation does not fit in the free blocks, the policy evicts whole
owners, in this order:

  1. never a pinned owner,
  2. lowest priority first,
  3. then least recently used (oldest `touch`/`allocate`).

Evicting whole owners keeps each agent's cache consistent: an agent's prefix is
either fully resident or fully gone, never half-present.

If the request cannot be satisfied even after evicting every unpinned owner, the
allocation fails with OutOfBlocks and the pool is left unchanged.

Run directly for the self-test; a passing run prints KV_LRU_EVICT_PASS.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

class OutOfBlocks(Exception):
    """Raised when an allocation cannot fit even after evicting every unpinned owner."""


@dataclass
class _Owner:
    blocks: List[int]
    priority: int
    pinned: bool
    last_used: int


@dataclass
class EvictionEvent:
    owner: str
    blocks_freed: int


class KVBlockPool:
    def __init__(self, capacity_blocks: int) -> None:
        if capacity_blocks <= 0:
            raise ValueError("capacity_blocks must be positive")
        self.capacity = capacity_blocks
        self._free: List[int] = list(range(capacity_blocks))
        self._owners: Dict[str, _Owner] = {}
        self._tick = 0
        self.evictions: List[EvictionEvent] = []

    # -- queries ------------------------------------------------------------

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    def blocks_of(self, owner: str) -> List[int]:
        return list(self._owners[owner].blocks) if owner in self._owners else []

    def owners(self) -> List[str]:
        return sorted(self._owners)

    def is_pinned(self, owner: str) -> bool:
        return self._owners[owner].pinned

    # -- mutations ----------------------------------------------------------

    def _now(self) -> int:
        self._tick += 1
        return self._tick

    def touch(self, owner: str) -> None:
        if owner not in self._owners:
            raise KeyError(owner)
        self._owners[owner].last_used = self._now()

    def set_pinned(self, owner: str, pinned: bool) -> None:
        if owner not in self._owners:
            raise KeyError(owner)
        self._owners[owner].pinned = pinned

    def release(self, owner: str) -> int:
        """Free an owner's blocks explicitly. Returns the number of blocks freed."""
        entry = self._owners.pop(owner, None)
        if entry is None:
            return 0
        self._free.extend(entry.blocks)
        return len(entry.blocks)

    def allocate(self, owner: str, n_blocks: int, priority: int = 0,
                 pinned: bool = False) -> List[int]:
        """Give `owner` n_blocks. Re-allocating an existing owner adds to its blocks."""
        if n_blocks <= 0:
            raise ValueError("n_blocks must be positive")
        if n_blocks > self.capacity:
            raise OutOfBlocks(f"{owner}: {n_blocks} blocks exceeds pool capacity {self.capacity}")
        needed = n_blocks - len(self._free)
        if needed > 0:
            victims = self._eviction_order(exclude=owner)
            reclaimable = sum(len(self._owners[v].blocks) for v in victims)
            if reclaimable < needed:
                raise OutOfBlocks(
                    f"{owner}: need {n_blocks}, free {len(self._free)}, "
                    f"reclaimable from unpinned owners {reclaimable}")
            for victim in victims:
                if len(self._free) >= n_blocks:
                    break
                freed = self.release(victim)
                self.evictions.append(EvictionEvent(owner=victim, blocks_freed=freed))

        taken = [self._free.pop() for _ in range(n_blocks)]
        entry = self._owners.get(owner)
        if entry is None:
            self._owners[owner] = _Owner(blocks=taken, priority=priority,
                                         pinned=pinned, last_used=self._now())
        else:
            entry.blocks.extend(taken)
            entry.priority = priority
            entry.pinned = pinned
            entry.last_used = self._now()
        return taken

    def _eviction_order(self, exclude: str) -> List[str]:
        candidates = [
            (o.priority, o.last_used, name)
            for name, o in self._owners.items()
            if not o.pinned and name != exclude
        ]
        candidates.sort()
        return [name for _, _, name in candidates]

    # -- invariants ---------------------------------------------------------

    def check_invariants(self) -> None:
        """Every block is either free or owned by exactly one owner; counts add up."""
        seen: Set[int] = set(self._free)
        if len(seen) != len(self._free):
            raise AssertionError("duplicate block in free list")
        for name, o in self._owners.items():
            for b in o.blocks:
                if b in seen:
                    raise AssertionError(f"block {b} of {name} also free or shared")
                seen.add(b)
        if len(seen) != self.capacity:
            raise AssertionError(f"accounting: {len(seen)} tracked vs capacity {self.capacity}")


# ---- Self-test --------------------------------------------------------------

def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Plain allocation within capacity, no evictions.
    pool = KVBlockPool(10)
    a = pool.allocate("agentA", 4)
    check(len(a) == 4 and pool.free_blocks == 6, "basic allocation accounting wrong")
    check(pool.evictions == [], "no eviction expected")
    pool.check_invariants()

    # 2. Lowest priority evicted first, even if more recently used.
    pool = KVBlockPool(6)
    pool.allocate("low", 3, priority=1)
    pool.allocate("high", 3, priority=5)
    pool.touch("low")  # low is now the most recent, but still lowest priority
    pool.allocate("new", 3, priority=3)
    check([e.owner for e in pool.evictions] == ["low"], f"priority eviction wrong: {pool.evictions}")
    check(pool.owners() == ["high", "new"], f"survivors wrong: {pool.owners()}")
    pool.check_invariants()

    # 3. Same priority: least recently used goes first.
    pool = KVBlockPool(4)
    pool.allocate("old", 2, priority=2)
    pool.allocate("recent", 2, priority=2)
    pool.touch("old")
    pool.allocate("incoming", 2, priority=2)
    check([e.owner for e in pool.evictions] == ["recent"], f"LRU tie-break wrong: {pool.evictions}")
    pool.check_invariants()

    # 4. Pinned owners are never evicted, even at lowest priority.
    pool = KVBlockPool(4)
    pool.allocate("pinned", 2, priority=0, pinned=True)
    pool.allocate("loose", 2, priority=9)
    pool.allocate("incoming", 2, priority=1)
    check(pool.owners() == ["incoming", "pinned"], f"pinned evicted: {pool.owners()}")
    check([e.owner for e in pool.evictions] == ["loose"], "wrong victim with pin")
    pool.check_invariants()

    # 5. Impossible request fails with OutOfBlocks and leaves the pool unchanged.
    pool = KVBlockPool(4)
    pool.allocate("p1", 2, pinned=True)
    pool.allocate("p2", 2, pinned=True)
    before = (pool.owners(), pool.free_blocks)
    try:
        pool.allocate("x", 1)
        failures.append("all-pinned pool should raise OutOfBlocks")
    except OutOfBlocks:
        pass
    check((pool.owners(), pool.free_blocks) == before, "failed allocation mutated the pool")
    pool.check_invariants()
    try:
        KVBlockPool(4).allocate("big", 5)
        failures.append("over-capacity request should raise")
    except OutOfBlocks:
        pass

    # 6. Unpinning makes an owner evictable again; release frees immediately.
    pool.set_pinned("p1", False)
    pool.allocate("x", 2)
    check("p1" not in pool.owners(), "unpinned owner should now be evictable")
    freed = pool.release("x")
    check(freed == 2 and "x" not in pool.owners(), "release accounting wrong")
    check(pool.release("nobody") == 0, "releasing unknown owner should be 0")
    pool.check_invariants()

    # 7. Re-allocating an existing owner extends its blocks.
    pool = KVBlockPool(8)
    pool.allocate("s", 2)
    pool.allocate("s", 3)
    check(len(pool.blocks_of("s")) == 5 and pool.free_blocks == 3, "extend accounting wrong")
    pool.check_invariants()

    # 8. Randomized operations keep every invariant and never evict a pinned owner.
    rng = random.Random(9001)
    pool = KVBlockPool(32)
    names = [f"agent{i}" for i in range(8)]
    for step in range(4000):
        op = rng.random()
        name = rng.choice(names)
        try:
            if op < 0.55:
                pinned_before = {n for n in pool.owners() if pool.is_pinned(n)}
                events_before = len(pool.evictions)
                pool.allocate(name, rng.randint(1, 6), priority=rng.randint(0, 4),
                              pinned=rng.random() < 0.2)
                # Only the evictions caused by THIS allocation count.
                for ev in pool.evictions[events_before:]:
                    if ev.owner in pinned_before:
                        failures.append(f"step {step}: pinned {ev.owner} was evicted")
            elif op < 0.75:
                pool.touch(name)
            elif op < 0.85:
                pool.set_pinned(name, rng.random() < 0.5)
            else:
                pool.release(name)
        except KeyError:
            pass
        except OutOfBlocks:
            pass
        pool.check_invariants()
        if len(failures) > 5:
            break

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures[:20]:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 8 groups passed (incl. 4000-step randomized invariant run)")
    print("KV_LRU_EVICT_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
