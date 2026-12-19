"""Radix-tree prefix KV cache index for instant system-prompt reuse.

Pillar 4 of Whisper ATLAS v3.0 Zero-Wrapper: prefix KV cache, no llama.cpp.

A compressed radix tree (patricia trie) over token-id sequences. Each stored
entry maps a token sequence to an opaque KV-block handle. For a new request the
index returns the LONGEST stored prefix of its tokens, so a shared system prompt
is found in O(length of the request) regardless of how many entries exist.

Operations:
  insert(tokens, handle)      store or replace the entry for `tokens`
  longest_prefix(tokens)      (matched_len, handle) for the longest stored prefix, or None
  remove(tokens)              drop an entry; returns True if it existed
  evict_lru(max_entries)      drop least-recently-used entries until at most max_entries remain

`longest_prefix` and `insert` refresh an entry's recency. Eviction removes the
entry whose last use is oldest; ties are impossible because every use takes a
fresh tick.

Run directly for the self-test; a passing run prints RADIX_KV_TREE_PASS.
"""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Tokens = Tuple[int, ...]


@dataclass
class _Node:
    # first token of child edge -> (edge label tokens, child)
    children: Dict[int, Tuple[Tokens, "_Node"]] = field(default_factory=dict)
    has_entry: bool = False
    handle: object = None


def _lcp(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class RadixKVIndex:
    def __init__(self) -> None:
        self._root = _Node()
        self._recency: Dict[Tokens, int] = {}  # entry key -> last-use tick
        self._tick = 0

    def __len__(self) -> int:
        return len(self._recency)

    def _touch(self, key: Tokens) -> None:
        self._tick += 1
        self._recency[key] = self._tick

    def insert(self, tokens: Sequence[int], handle: object) -> None:
        key = tuple(tokens)
        node = self._root
        i = 0
        while True:
            if i == len(key):
                node.has_entry = True
                node.handle = handle
                break
            first = key[i]
            if first not in node.children:
                leaf = _Node(has_entry=True, handle=handle)
                node.children[first] = (key[i:], leaf)
                break
            edge, child = node.children[first]
            common = _lcp(edge, key[i:])
            if common == len(edge):
                node = child
                i += common
                continue
            # Split the edge at `common`.
            mid = _Node()
            mid.children[edge[common]] = (edge[common:], child)
            node.children[first] = (edge[:common], mid)
            node = mid
            i += common
        self._touch(key)

    def longest_prefix(self, tokens: Sequence[int]) -> Optional[Tuple[int, object]]:
        key = tuple(tokens)
        node = self._root
        i = 0
        best: Optional[Tuple[int, Tokens]] = None
        best_handle = None
        while True:
            if node.has_entry:
                best = (i, key[:i])
                best_handle = node.handle
            if i == len(key) or key[i] not in node.children:
                break
            edge, child = node.children[key[i]]
            if key[i:i + len(edge)] != edge:
                break
            node = child
            i += len(edge)
        if best is None:
            return None
        self._touch(best[1])
        return best[0], best_handle

    def remove(self, tokens: Sequence[int]) -> bool:
        key = tuple(tokens)
        node = self._root
        i = 0
        while i < len(key):
            if key[i] not in node.children:
                return False
            edge, child = node.children[key[i]]
            if key[i:i + len(edge)] != edge:
                return False
            node = child
            i += len(edge)
        if not node.has_entry:
            return False
        node.has_entry = False
        node.handle = None
        self._recency.pop(key, None)
        return True

    def evict_lru(self, max_entries: int) -> List[Tokens]:
        if max_entries < 0:
            raise ValueError("max_entries must be >= 0")
        evicted: List[Tokens] = []
        while len(self._recency) > max_entries:
            victim = min(self._recency, key=self._recency.__getitem__)
            self.remove(victim)
            evicted.append(victim)
        return evicted


# ---- Self-test --------------------------------------------------------------

class _NaiveIndex:
    """Reference model: a plain dict with linear-scan prefix search."""

    def __init__(self) -> None:
        self.entries: Dict[Tokens, object] = {}
        self.recency: Dict[Tokens, int] = {}
        self.tick = 0

    def _touch(self, k: Tokens) -> None:
        self.tick += 1
        self.recency[k] = self.tick

    def insert(self, tokens, handle):
        k = tuple(tokens)
        self.entries[k] = handle
        self._touch(k)

    def longest_prefix(self, tokens):
        k = tuple(tokens)
        best = None
        for e in self.entries:
            if len(e) <= len(k) and k[:len(e)] == e and (best is None or len(e) > len(best)):
                best = e
        if best is None:
            return None
        self._touch(best)
        return len(best), self.entries[best]

    def remove(self, tokens):
        k = tuple(tokens)
        if k not in self.entries:
            return False
        del self.entries[k]
        self.recency.pop(k, None)
        return True


def _self_test() -> List[str]:
    failures: List[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Shared system prompt: longest stored prefix wins.
    idx = RadixKVIndex()
    system = [1, 2, 3, 4, 5, 6, 7, 8]
    idx.insert(system, "sys-kv")
    idx.insert(system + [9, 10], "sys+turn1-kv")
    req = system + [9, 10, 11, 12]
    check(idx.longest_prefix(req) == (10, "sys+turn1-kv"), f"longest wrong: {idx.longest_prefix(req)}")
    check(idx.longest_prefix(system + [99]) == (8, "sys-kv"), "system prefix not found")
    check(idx.longest_prefix([1, 2]) is None, "shorter than any entry should miss")
    check(idx.longest_prefix([7, 7]) is None, "divergent request should miss")

    # 2. Edge splitting: entries that share a partial edge.
    idx2 = RadixKVIndex()
    idx2.insert([1, 2, 3, 4], "A")
    idx2.insert([1, 2, 9], "B")
    check(idx2.longest_prefix([1, 2, 3, 4, 5]) == (4, "A"), "split broke A")
    check(idx2.longest_prefix([1, 2, 9, 0]) == (3, "B"), "split broke B")
    check(idx2.longest_prefix([1, 2]) is None, "split created a false entry at [1,2]")
    idx2.insert([1, 2], "mid")
    check(idx2.longest_prefix([1, 2, 5]) == (2, "mid"), "mid entry after split missed")
    check(len(idx2) == 3, f"size {len(idx2)}")

    # 3. Replace existing entry; empty sequence as an entry.
    idx2.insert([1, 2, 3, 4], "A2")
    check(idx2.longest_prefix([1, 2, 3, 4]) == (4, "A2"), "replace failed")
    check(len(idx2) == 3, "replace changed size")
    idx3 = RadixKVIndex()
    idx3.insert([], "empty")
    check(idx3.longest_prefix([5, 6]) == (0, "empty"), "empty entry should match any request")

    # 4. Remove: exact only; lookups fall back to shorter entries.
    idx.insert(system, "sys-kv")  # already there; ensure still one entry
    check(idx.remove(system + [9, 10]) is True, "remove existing failed")
    check(idx.remove(system + [9, 10]) is False, "double remove should be False")
    check(idx.remove([1, 2, 3]) is False, "removing a non-entry should be False")
    check(idx.longest_prefix(req) == (8, "sys-kv"), "fallback after remove wrong")

    # 5. LRU eviction: least recently used goes first; lookups refresh recency.
    lru = RadixKVIndex()
    lru.insert([1], "a")
    lru.insert([2], "b")
    lru.insert([3], "c")
    lru.longest_prefix([1, 9])          # refresh "a"
    evicted = lru.evict_lru(2)
    check(evicted == [(2,)], f"LRU evicted wrong entry: {evicted}")
    check(lru.longest_prefix([2]) is None and lru.longest_prefix([1]) is not None,
          "LRU victim still present or survivor missing")
    check(lru.evict_lru(5) == [], "no eviction should happen under the cap")
    try:
        lru.evict_lru(-1)
        failures.append("negative cap should raise")
    except ValueError:
        pass

    # 6. Differential test against the naive model on random operations.
    rng = random.Random(4242)
    tree, naive = RadixKVIndex(), _NaiveIndex()
    for step in range(3000):
        op = rng.random()
        seq = [rng.randrange(4) for _ in range(rng.randint(0, 7))]
        if op < 0.4:
            tree.insert(seq, step)
            naive.insert(seq, step)
        elif op < 0.8:
            got = tree.longest_prefix(seq)
            want = naive.longest_prefix(seq)
            check(got == want, f"step {step}: lookup {seq} tree={got} naive={want}")
        else:
            got = tree.remove(seq)
            want = naive.remove(seq)
            check(got == want, f"step {step}: remove {seq} tree={got} naive={want}")
        if len(failures) > 5:
            break
    check(len(tree) == len(naive.entries), f"final size tree={len(tree)} naive={len(naive.entries)}")

    return failures


def main(argv=None) -> int:
    failures = _self_test()
    if failures:
        for msg in failures[:20]:
            print("FAIL:", msg)
        return 1
    print("self-test checks: 6 groups passed (incl. 3000-op differential vs naive model)")
    print("RADIX_KV_TREE_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
