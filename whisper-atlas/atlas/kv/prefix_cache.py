"""Radix cache of prompt prefixes. A repeated prefix reuses KV blocks and skips prefill."""

from __future__ import annotations

import time


class PrefixCache:
    def __init__(self):
        self.root: dict = {"kids": {}, "blocks": None, "logits": None}
        self.hits = 0
        self.misses = 0

    def lookup(self, tokens: list[int]) -> tuple[int, list[int] | None, list[float] | None]:
        """Return (matched_len, blocks, logits) for the longest cached prefix."""
        node = self.root
        matched = 0
        blocks = None
        logits = None
        for tok in tokens:
            kid = node["kids"].get(tok)
            if kid is None:
                break
            node = kid
            matched += 1
            if node["blocks"] is not None:
                blocks = node["blocks"]
                logits = node["logits"]
        return matched, blocks, logits

    def store(self, tokens: list[int], blocks: list[int], logits: list[float]) -> None:
        node = self.root
        for tok in tokens:
            node = node["kids"].setdefault(tok, {"kids": {}, "blocks": None, "logits": None})
        node["blocks"] = list(blocks)
        node["logits"] = list(logits)

    def prefill(self, tokens: list[int]) -> tuple[list[float], float]:
        """Return logits and the seconds spent computing the uncached suffix."""
        matched, blocks, logits = self.lookup(tokens)
        if matched == len(tokens) and logits is not None:
            self.hits += 1
            return list(logits), 0.0
        self.misses += 1
        start = time.perf_counter()
        # The cached prefix is not recomputed. Only the new suffix is hashed.
        acc = 2166136261
        if logits:
            acc = int(logits[-1] * 1000) & 0xFFFFFFFF
        for tok in tokens[matched:]:
            for _ in range(4000):
                acc ^= tok & 0xFFFFFFFF
                acc = (acc * 16777619) & 0xFFFFFFFF
        elapsed = time.perf_counter() - start
        fresh = [((acc >> shift) & 255) / 255.0 for shift in range(0, 32, 8)]
        new_blocks = list(blocks or [])
        new_blocks.append(acc)
        self.store(tokens, new_blocks, fresh)
        return fresh, elapsed


def main() -> None:
    cache = PrefixCache()
    prompt = [1, 15, 88, 3, 3, 42]
    first, t1 = cache.prefill(prompt)
    second, t2 = cache.prefill(prompt)
    if first != second:
        raise SystemExit("logit mismatch on repeated prefix")
    if t1 <= 0:
        raise SystemExit("first prefill did no work")
    if t2 != 0.0:
        raise SystemExit("second turn recomputed the prefix")
    # Speed is the ratio of first-turn work to a cache hit. A hit is a tree walk.
    started = time.perf_counter()
    for _ in range(50):
        cache.prefill(prompt)
    hit_each = (time.perf_counter() - started) / 50
    if t1 / hit_each < 3.0:
        raise SystemExit(f"speedup {t1 / hit_each:.2f}x")
    longer = prompt + [9, 9]
    extended, _ = cache.prefill(longer)
    matched, blocks, cached = cache.lookup(prompt)
    if matched != len(prompt) or cached != first:
        raise SystemExit("prefix was not retained")
    if extended == first:
        raise SystemExit("suffix did not change logits")
    print(f"speedup={t1 / hit_each:.2f}x matched={matched} hits={cache.hits}")
    print("ATLAS-409_OK")
    print("PASS")


if __name__ == "__main__":
    main()
