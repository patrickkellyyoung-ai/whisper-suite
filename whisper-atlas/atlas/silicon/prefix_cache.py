"""SILICON-097: Prefix KV Cache Reuse (instant TTFT on shared system prompts).

vLLM-style prefix caching over paged KV blocks: each full block's
identity is a hash chain ``h_i = sha256(h_{i-1} || block_tokens)`` so a
cached block is reusable only when the *entire preceding context*
matches - the property that makes prefix reuse sound for causal
attention.  Blocks carry reference counts (in-use blocks are never
evicted) and are freed LRU-first once unreferenced.

>>> cache = PrefixKVCache(block_size=4, capacity_blocks=64)
... cache.get_computed_blocks(system_prompt + question)
... cache.allocate_computed(tokens, compute_block)   # hits shared prefix

Zero llama.cpp dependency; the compute callback is injected so the
same cache drives CPU tensors in tests or CUDA KV tensors in prod.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

__all__ = ["PrefixKVCache", "CacheFullError", "PrefixLookup"]

_ROOT = hashlib.sha256(b"whisp-prefix-root-v1").digest()


class CacheFullError(RuntimeError):
    pass


@dataclass
class _Block:
    tokens: tuple
    payload: object
    refcount: int = 0
    last_used: int = 0


@dataclass(frozen=True)
class PrefixLookup:
    hit_blocks: int
    hit_tokens: int
    block_hashes: tuple   # hash chain prefixes for the hit blocks


def _chain_hash(parent: bytes, block_tokens: Sequence[int]) -> bytes:
    h = hashlib.sha256()
    h.update(parent)
    h.update(struct.pack(f"<{len(block_tokens)}q", *(int(t) for t in block_tokens)))
    return h.digest()


class PrefixKVCache:
    def __init__(self, block_size: int = 16, capacity_blocks: int = 1024):
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if capacity_blocks < 1:
            raise ValueError(f"capacity_blocks must be >= 1, got {capacity_blocks}")
        self.block_size = block_size
        self.capacity_blocks = capacity_blocks
        self._blocks: dict = {}   # hash bytes -> _Block
        self._tick = 0
        self.stats = {"hits": 0, "misses": 0, "hit_blocks": 0,
                      "hit_tokens": 0, "computed_tokens": 0, "evictions": 0}

    # -- hashing --
    def _block_hashes(self, tokens: Sequence[int]) -> list:
        hashes = []
        parent = _ROOT
        full = len(tokens) // self.block_size
        for i in range(full):
            block = tuple(int(t) for t in tokens[i * self.block_size:(i + 1) * self.block_size])
            parent = _chain_hash(parent, block)
            hashes.append(parent)
        return hashes

    # -- lookup --
    def lookup(self, tokens: Sequence[int]) -> PrefixLookup:
        """Longest cached full-block prefix of `tokens` (does not pin)."""
        hits = 0
        hit_hashes = []
        for h in self._block_hashes(tokens):
            entry = self._blocks.get(h)
            if entry is None:
                break
            self._tick += 1
            entry.last_used = self._tick
            hits += 1
            hit_hashes.append(h)
            self.stats["hit_blocks"] += 1
            self.stats["hit_tokens"] += self.block_size
        return PrefixLookup(hits, hits * self.block_size, tuple(hit_hashes))

    def get_computed_blocks(self, tokens: Sequence[int]) -> list:
        """Payloads for the cached prefix blocks of `tokens` (pinned)."""
        look = self.lookup(tokens)
        payloads = []
        for h in look.block_hashes:
            entry = self._blocks[h]
            entry.refcount += 1
            payloads.append(entry.payload)
        return payloads

    # -- allocation --
    def allocate_computed(self, tokens: Sequence[int],
                          compute_fn: Callable[[tuple, int, int], object]) -> tuple:
        """Resolve `tokens` against the cache, computing missing blocks.

        compute_fn(block_tokens, block_index, start_pos) -> payload.
        Returns (payloads_for_all_full_blocks, tokens_reused).  Full
        blocks in the result are pinned (refcount incremented) and
        must be balanced with release().
        """
        tokens = [int(t) for t in tokens]
        hashes = self._block_hashes(tokens)
        payloads: list = []
        reused = 0
        hit_prefix = True
        for i, h in enumerate(hashes):
            entry = self._blocks.get(h) if hit_prefix else None
            if entry is not None:
                self._tick += 1
                entry.last_used = self._tick
                entry.refcount += 1
                payloads.append(entry.payload)
                reused += self.block_size
                self.stats["hits"] += 1
                self.stats["hit_blocks"] += 1
                self.stats["hit_tokens"] += self.block_size
                continue
            hit_prefix = False
            self.stats["misses"] += 1
            block_tokens = tuple(tokens[i * self.block_size:(i + 1) * self.block_size])
            self._evict_if_needed(1)
            payload = compute_fn(block_tokens, i, i * self.block_size)
            self.stats["computed_tokens"] += self.block_size
            self._blocks[h] = _Block(block_tokens, payload, refcount=1,
                                     last_used=self._tick + 1)
            self._tick += 1
            payloads.append(payload)
        return payloads, reused

    def release(self, tokens: Sequence[int]) -> None:
        """Drop one pin per full block of `tokens` (as get_computed_blocks)."""
        for h in self._block_hashes(tokens):
            entry = self._blocks.get(h)
            if entry is not None and entry.refcount > 0:
                entry.refcount -= 1

    # -- eviction --
    def _evict_if_needed(self, incoming_blocks: int) -> None:
        while len(self._blocks) + incoming_blocks > self.capacity_blocks:
            victim_hash = None
            victim_tick = None
            for h, entry in self._blocks.items():
                if entry.refcount == 0 and (victim_tick is None
                                            or entry.last_used < victim_tick):
                    victim_hash, victim_tick = h, entry.last_used
            if victim_hash is None:
                raise CacheFullError(
                    "prefix cache full: all blocks are pinned by live sequences")
            del self._blocks[victim_hash]
            self.stats["evictions"] += 1

    # -- introspection --
    def __len__(self) -> int:
        return len(self._blocks)

    def cached_blocks(self) -> int:
        return len(self._blocks)

    def free_blocks(self) -> int:
        return self.capacity_blocks - len(self._blocks)
