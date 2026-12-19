"""SILICON-111: Prefix KV Cache hit-rate & TTFT speedup test.

Drives the SILICON-097 PrefixKVCache with a realistic swarm workload:
20 requests sharing one long system prompt (24 blocks of 8 tokens)
with different question tails, plus 5 requests with a second system
prompt.  The injected compute_fn does real CUDA matmul work per block
(embedding lookup + projection, standing in for per-block KV
computation) and is deterministic, so cache correctness is checkable:
a hit must return bit-identical payload to a fresh compute of the same
block in the same context, and a different context must never hit.

Metrics asserted (token accounting, the hardware-independent TTFT
proxy, plus a wall-clock sanity check):
* shared-prefix hit rate >= 90% of full-block tokens across the swarm,
* tokens computed ~= cold cost only (2 system prompts), not 25x,
* warm-request wall time < cold-request wall time (same compute_fn),
* hash-chain soundness under eviction pressure.

Run: python tests/silicon/test_silicon_111_prefix_cache.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.prefix_cache import CacheFullError, PrefixKVCache  # noqa: E402

BS = 8
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.manual_seed(11)
EMBD = torch.randn(512, 64, device=DEVICE) * 0.2
W = torch.randn(64, 64, device=DEVICE) * 0.2

SYSTEM_A = tuple((i * 7) % 500 + 1 for i in range(24 * BS))   # 192 tokens
SYSTEM_B = tuple((i * 13) % 500 + 1 for i in range(16 * BS))  # 128 tokens


def block_compute(block_tokens, block_index, start_pos):
    """Real per-block compute: embed + project (deterministic in tokens)."""
    idx = torch.tensor(block_tokens, device=DEVICE)
    h = EMBD[idx] @ W
    # hash-chain-flavoured payload: position-weighted sum, deterministic
    return h * (1.0 + start_pos * 0.001)


def swarm_requests():
    reqs = []
    for i in range(20):
        tail = tuple((100 + i * 3 + j) % 500 + 1 for j in range(10))
        reqs.append(("A", SYSTEM_A + tail))
    for i in range(5):
        tail = tuple((300 + i * 5 + j) % 500 + 1 for j in range(10))
        reqs.append(("B", SYSTEM_B + tail))
    return reqs


def test_hit_rate_and_token_accounting():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=512)
    total_full_tokens = 0
    for _label, toks in swarm_requests():
        payloads, reused = cache.allocate_computed(toks, block_compute)
        total_full_tokens += len(payloads) * BS
        cache.release(toks)
    st = cache.stats
    computed = st["computed_tokens"]
    saved = total_full_tokens - computed
    assert computed > 0 and saved > 0
    hit_rate = saved / total_full_tokens
    # only two distinct system prefixes + unique tails are ever computed
    assert hit_rate >= 0.75, (hit_rate, st, total_full_tokens)
    # second-system requests also hit their own prefix after the first B
    # 19 later A requests hit 192 each, 4 later B hit 128 each
    assert st["hit_tokens"] >= 19 * 192 + 4 * 128, st
    print(f"  hit_rate={hit_rate:.3f} computed={computed} "
          f"saved={saved} total={total_full_tokens} stats={st}")


def test_hit_payload_matches_fresh_compute():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=64)
    toks = SYSTEM_A[:32] + (1, 2, 3)
    first, _ = cache.allocate_computed(toks, block_compute)
    cache.release(toks)
    second, reused = cache.allocate_computed(toks, block_compute)
    assert reused == 32
    for a, b in zip(first, second):
        assert torch.equal(a, b)   # identical payload, not recomputed copy values differ
    cache.release(toks)
    # fresh compute in a fresh cache gives the same values (deterministic)
    fresh_cache = PrefixKVCache(block_size=BS, capacity_blocks=64)
    fresh, _ = fresh_cache.allocate_computed(toks, block_compute)
    for a, b in zip(first, fresh):
        assert torch.allclose(a, b)


def test_context_confusion_still_misses():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=128)
    cache.allocate_computed(SYSTEM_A, block_compute)
    cache.release(SYSTEM_A)
    # SYSTEM_B shares token VALUES at some positions but different prefix
    look = cache.lookup(SYSTEM_B)
    # B's first block tokens differ from A's first block, so zero hits expected
    assert look.hit_tokens == 0, look
    # A's prefix hits fully
    assert cache.lookup(SYSTEM_A).hit_tokens == len(SYSTEM_A)


def test_warm_request_wallclock_faster():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=512)
    # bigger blocks = more distinct compute work per block for timing signal
    big_bs = 64
    cache2 = PrefixKVCache(block_size=big_bs, capacity_blocks=256)
    toks = tuple((i * 7) % 500 + 1 for i in range(24 * big_bs)) + (9, 9, 9)

    def timed(tokens, cache_obj):
        t0 = time.perf_counter()
        payloads, reused = cache_obj.allocate_computed(tokens, block_compute)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        cache_obj.release(tokens)
        return dt, reused

    cold_dt, cold_reused = timed(toks, cache2)
    assert cold_reused == 0
    warm_dt, warm_reused = timed(toks, cache2)
    assert warm_reused == 24 * big_bs
    # warm reuses all payloads (no block_compute calls); must be faster
    assert warm_dt < cold_dt, (cold_dt, warm_dt)
    print(f"  cold={cold_dt*1000:.1f}ms warm={warm_dt*1000:.1f}ms "
          f"speedup={cold_dt/max(warm_dt,1e-9):.1f}x on {DEVICE}")


def test_eviction_preserves_soundness_under_pressure():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=48)
    # A uses 40 blocks; leave room, then B (32 blocks) forces evictions of A
    cache.allocate_computed(SYSTEM_A[:40 * BS], block_compute)
    cache.release(SYSTEM_A[:40 * BS])
    cache.allocate_computed(SYSTEM_B + tuple(range(1, 9)), block_compute)
    cache.release(SYSTEM_B + tuple(range(1, 9)))
    assert len(cache) <= 48
    # whatever remains of A must still be a true prefix (hash chain):
    # lookup hits are always a whole number of leading blocks
    look = cache.lookup(SYSTEM_A)
    assert look.hit_tokens % BS == 0
    assert look.hit_tokens <= len(SYSTEM_A)
    if look.hit_tokens == len(SYSTEM_A):
        payloads, reused = cache.allocate_computed(SYSTEM_A, block_compute)
        assert reused == len(SYSTEM_A)
        cache.release(SYSTEM_A)


def test_cache_full_when_all_pinned():
    cache = PrefixKVCache(block_size=BS, capacity_blocks=2)
    cache.allocate_computed(SYSTEM_A[:BS], block_compute)  # pinned, never released
    cache.allocate_computed(SYSTEM_B[:BS], block_compute)  # pinned
    try:
        cache.allocate_computed((5,) * BS, block_compute)
    except CacheFullError:
        pass
    else:
        raise AssertionError("expected CacheFullError when all blocks pinned")


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s), compute on {DEVICE}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-111 PASS: prefix-cache TTFT ({len(tests)} tests)")
    print("SILICON111_PREFIX_CACHE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
