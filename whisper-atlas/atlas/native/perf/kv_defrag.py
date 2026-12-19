"""ATLAS3-140: KV cache defragmenter & compaction pass during idle windows.

Layers an idle-window compaction policy over the SILICON-096
``PagedKVCache``:

* **Fragmentation accounting** - free blocks split into
  ``free_runs``; external fragmentation is measured against the
  largest contiguous free run.  Internal waste (reserved-but-unused
  tail of the last block per sequence) is tracked separately.
* **Idle detection** - ``is_idle()`` is true only when no decode
  step ran within ``idle_after_s`` AND no request is pending
  admission; defrag never interrupts active generation.
* **Compaction** - ``compact()`` rewrites the block table so live
  sequences occupy the lowest physical blocks in stable order,
  returning a ``{old_block: new_block}`` remap the caller applies
  to its KV tensors.  Payload tokens per sequence are preserved
  exactly (verified against a shadow copy in tests).
* **Policy** - ``maybe_compact()`` compacts only in idle windows
  and only past a fragmentation threshold, returning a
  :class:`DefragReport`; ``defrag_if_needed`` is the one-call gate
  the decode loop invokes between steps.

Zero external inference-server spawns.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from atlas.silicon.continuous_batch import PagedKVCache

__all__ = [
    "FragmentationReport", "DefragReport", "KVDefragmenter",
    "DefragError",
]


class DefragError(RuntimeError):
    pass


@dataclass
class FragmentationReport:
    total_blocks: int
    free_blocks: int
    live_sequences: int
    free_runs: int
    largest_free_run: int
    external_fragmentation: float    # 1 - largest_run/free (0 if none free)
    internal_waste_blocks: int

    def to_dict(self):
        return {"total_blocks": self.total_blocks,
                "free_blocks": self.free_blocks,
                "live_sequences": self.live_sequences,
                "free_runs": self.free_runs,
                "largest_free_run": self.largest_free_run,
                "external_fragmentation": round(self.external_fragmentation, 4),
                "internal_waste_blocks": self.internal_waste_blocks}


@dataclass
class DefragReport:
    compacted: bool
    reason: str
    before: FragmentationReport
    after: Optional[FragmentationReport] = None
    remap: dict = field(default_factory=dict)
    blocks_moved: int = 0
    duration_ms: float = 0.0

    def to_dict(self):
        return {"compacted": self.compacted, "reason": self.reason,
                "before": self.before.to_dict(),
                "after": self.after.to_dict() if self.after else None,
                "blocks_moved": self.blocks_moved,
                "duration_ms": self.duration_ms,
                "remap_size": len(self.remap)}


class KVDefragmenter:
    def __init__(self, cache: PagedKVCache, idle_after_s: float = 2.0,
                 frag_threshold: float = 0.25,
                 clock: Callable[[], float] = time.time):
        self.cache = cache
        self.idle_after_s = idle_after_s
        self.frag_threshold = frag_threshold
        self._clock = clock
        self._last_activity = clock()
        self._pending = 0          # externally-tracked pending admissions
        self.compaction_count = 0
        self.last_report: Optional[DefragReport] = None

    # -- activity tracking -------------------------------------------------
    def note_activity(self) -> None:
        self._last_activity = self._clock()

    def note_step(self) -> None:
        self._last_activity = self._clock()

    def set_pending(self, n: int) -> None:
        if n < 0:
            raise DefragError("pending count must be >= 0")
        self._pending = n

    def is_idle(self, now: Optional[float] = None) -> bool:
        now = self._clock() if now is None else now
        return (now - self._last_activity) >= self.idle_after_s and self._pending == 0

    # -- fragmentation --------------------------------------------------------
    def _occupied_blocks(self) -> set:
        occ = set()
        for table in self.cache._tables.values():  # noqa: SLF001 - same-stack collaborator
            occ.update(table)
        return occ

    def fragmentation(self) -> FragmentationReport:
        cache = self.cache
        occupied = self._occupied_blocks()
        free = cache.num_blocks - len(occupied)
        # free runs over physical block ids 0..num_blocks-1
        runs, cur = 0, 0
        largest = 0
        in_run = False
        for b in range(cache.num_blocks):
            if b not in occupied:
                cur += 1
                if not in_run:
                    runs += 1
                    in_run = True
                largest = max(largest, cur)
            else:
                cur = 0
                in_run = False
        ext = 0.0 if free == 0 else 1.0 - (largest / free)
        waste = 0
        for seq_id, n_tokens in cache._lengths.items():  # noqa: SLF001
            table = cache._tables.get(seq_id, [])
            allocated_tokens = len(table) * cache.block_size
            if allocated_tokens > n_tokens and n_tokens % cache.block_size != 0:
                waste += 1  # final partial block counts as one waste block
        return FragmentationReport(
            total_blocks=cache.num_blocks, free_blocks=free,
            live_sequences=len(cache._tables),
            free_runs=runs, largest_free_run=largest,
            external_fragmentation=round(ext, 4),
            internal_waste_blocks=waste)

    # -- compaction --------------------------------------------------------------
    def compact(self, force: bool = False) -> DefragReport:
        t0 = time.perf_counter()
        before = self.fragmentation()
        if not force and not self.is_idle():
            report = DefragReport(False, "not idle (active generation or pending work)", before)
            self.last_report = report
            return report
        if before.free_blocks == 0 or before.external_fragmentation == 0.0:
            report = DefragReport(False, "no fragmentation to compact", before, before)
            self.last_report = report
            return report

        cache = self.cache
        # stable order: sequences by first physical block (then id) keep
        # their relative order; blocks packed from physical id 0 upward.
        ordered = sorted(
            cache._tables.items(),  # noqa: SLF001
            key=lambda kv: (min(kv[1]) if kv[1] else 10**9, kv[0]))
        remap: dict = {}
        new_tables: dict = {}
        next_block = 0
        moved = 0
        for seq_id, table in ordered:
            new_table = []
            for old in table:
                if old != next_block:
                    remap[int(old)] = int(next_block)
                    moved += 1
                new_table.append(next_block)
                next_block += 1
            new_tables[seq_id] = new_table
        # rebuild the free list: every block >= next_block is free;
        # descending order so pop() hands out the lowest free id first
        # (matching PagedKVCache's initial free-list convention).
        cache._tables.clear()
        cache._tables.update(new_tables)
        cache._free.clear()
        cache._free.extend(range(cache.num_blocks - 1, next_block - 1, -1))

        after = self.fragmentation()
        self.compaction_count += 1
        report = DefragReport(
            compacted=True,
            reason=f"compacted {moved} block(s); frag {before.external_fragmentation}->{after.external_fragmentation}",
            before=before, after=after, remap=remap, blocks_moved=moved,
            duration_ms=round((time.perf_counter() - t0) * 1000, 3))
        self.last_report = report
        return report

    def maybe_compact(self, force: bool = False) -> DefragReport:
        """Idle-window policy gate: compact only when idle AND fragmented."""
        before = self.fragmentation()
        if not self.is_idle():
            report = DefragReport(False, "not idle", before)
            self.last_report = report
            return report
        if before.external_fragmentation < self.frag_threshold:
            report = DefragReport(
                False,
                f"fragmentation {before.external_fragmentation} below threshold {self.frag_threshold}",
                before, before)
            self.last_report = report
            return report
        return self.compact(force=True)

    def defrag_if_needed(self) -> DefragReport:
        return self.maybe_compact()


def next_block_range(n: int) -> range:
    return range(n)
