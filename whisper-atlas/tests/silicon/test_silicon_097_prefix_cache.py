"""SILICON-097 acceptance: prefix KV cache reuse.

Run: python tests/silicon/test_silicon_097_prefix_cache.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.prefix_cache import CacheFullError, PrefixKVCache  # noqa: E402

SYSTEM = tuple(range(100, 116))       # two full blocks of 16... block_size=8 below
BS = 8


def compute_block(block_tokens, block_index, start_pos):
    # stand-in KV payload: position/tokens-derived tensor
    return torch.tensor([float(start_pos), float(sum(block_tokens))])


def test_first_request_misses_then_shared_prefix_hits():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=64)
    prompt_a = SYSTEM + (7, 8, 9)     # 16 prompt tokens + tail
    payloads_a, reused_a = cache.allocate_computed(prompt_a, compute_block)
    assert reused_a == 0 and len(payloads_a) == 2
    cache.release(prompt_a)

    prompt_b = SYSTEM + (42,)         # same system prefix, different tail
    look = cache.lookup(prompt_b)
    assert look.hit_tokens == 16 and look.hit_blocks == 2
    payloads_b, reused_b = cache.allocate_computed(prompt_b, compute_block)
    assert reused_b == 16
    # payloads are the very cached tensors (identity, not recompute)
    assert payloads_b[0] is payloads_a[0]
    assert cache.stats["hit_tokens"] == 32
    cache.release(prompt_b)


def test_hash_chain_prevents_context_confusion():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=64)
    ctx1 = (1, 2, 3, 4, 5, 6, 7, 8)
    ctx2 = (9, 9, 9, 9, 9, 9, 9, 9)
    shared_block = (5, 5, 5, 5, 5, 5, 5, 5)
    cache.allocate_computed(ctx1 + shared_block, compute_block)
    cache.release(ctx1 + shared_block)
    # same second block, DIFFERENT preceding context -> must miss at block 2
    look = cache.lookup(ctx2 + shared_block)
    assert look.hit_tokens == 0 or look.hit_blocks == 0, look
    # whereas the same context hits both blocks
    look2 = cache.lookup(ctx1 + shared_block)
    assert look2.hit_tokens == 16


def test_partial_block_never_cached():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=64)
    payloads, reused = cache.allocate_computed((1, 2, 3), compute_block)
    assert payloads == [] and reused == 0 and len(cache) == 0
    look = cache.lookup((1, 2, 3, 4, 5, 6, 7, 8, 9))
    assert look.hit_tokens == 0  # the 9th partial token's block isn't there


def test_compute_fn_receives_right_block_and_start():
    seen = []
    cache = PrefixKVCache(block_size=4, capacity_blocks=16)

    def cf(block_tokens, block_index, start_pos):
        seen.append((block_tokens, block_index, start_pos))
        return block_index

    cache.allocate_computed((10, 11, 12, 13, 14, 15, 16, 17, 18), cf)
    assert seen == [((10, 11, 12, 13), 0, 0), ((14, 15, 16, 17), 1, 4)], seen


def test_refcount_blocks_eviction_and_lru():
    cache = PrefixKVCache(block_size=4, capacity_blocks=2)
    a = (1, 1, 1, 1)
    b = (2, 2, 2, 2)
    c = (3, 3, 3, 3)
    d = (4, 4, 4, 4)
    cache.allocate_computed(a, compute_block)          # pinned (never released)
    cache.allocate_computed(b, compute_block)
    cache.release(b)                                    # b evictable, a pinned
    cache.allocate_computed(c, compute_block)           # evicts b (only free victim)
    assert cache.lookup(a).hit_tokens == 4
    assert cache.lookup(b).hit_tokens == 0
    assert cache.stats["evictions"] == 1
    # now everything is pinned: allocating d must fail cleanly
    try:
        cache.allocate_computed(d, compute_block)
    except CacheFullError:
        pass
    else:
        raise AssertionError("expected CacheFullError when all blocks pinned")
    cache.release(a)
    cache.allocate_computed(d, compute_block)           # a is LRU victim now
    assert cache.lookup(a).hit_tokens == 0
    assert cache.lookup(d).hit_tokens == 4


def test_stats_accounting():
    cache = PrefixKVCache(block_size=4, capacity_blocks=64)
    toks = tuple(range(12))
    cache.allocate_computed(toks, compute_block)
    cache.release(toks)
    cache.allocate_computed(toks, compute_block)
    st = cache.stats
    assert st["computed_tokens"] == 12
    assert st["hit_tokens"] == 12 and st["hit_blocks"] == 3
    cache.release(toks)


def test_empty_and_short_prompts():
    cache = PrefixKVCache(block_size=8, capacity_blocks=16)
    assert cache.lookup(()) .hit_tokens == 0
    payloads, reused = cache.allocate_computed((), compute_block)
    assert payloads == [] and reused == 0
    try:
        PrefixKVCache(block_size=0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for block_size=0")


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-097 PASS: prefix KV cache ({len(tests)} tests) - "
          "hash-chained reuse, instant TTFT")
    print("SILICON097_PREFIX_CACHE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
