"""ATLAS3-140 acceptance: KV cache defragmenter & idle compaction.

Run: python tests/silicon/test_kv_defrag_140.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.perf.kv_defrag import KVDefragmenter  # noqa: E402
from atlas.silicon.continuous_batch import PagedKVCache  # noqa: E402


def fragmented_cache():
    """Block layout: A(0,1) B(2) .free(3) C(4,5) .free(6,7...) -> fragmented."""
    cache = PagedKVCache(num_blocks=16, block_size=4)
    cache.allocate("A", 8)          # blocks popped from free list end...
    cache.allocate("B", 4)
    cache.allocate("C", 8)
    cache.free("B")                 # punch a hole between A and C
    return cache


def test_fragmentation_report_shape():
    d = KVDefragmenter(fragmented_cache())
    rep = d.fragmentation()
    assert rep.total_blocks == 16
    assert rep.free_blocks == 16 - 4
    assert rep.live_sequences == 2
    assert rep.free_runs >= 2
    assert rep.external_fragmentation > 0
    print("frag:", rep.to_dict())


def test_idle_detection_with_fake_clock():
    now = [100.0]
    d = KVDefragmenter(fragmented_cache(), idle_after_s=2.0, clock=lambda: now[0])
    assert d.is_idle() is False            # just constructed (activity stamp)
    now[0] += 2.0
    assert d.is_idle() is True
    d.note_activity()
    assert d.is_idle() is False
    now[0] += 5
    d.set_pending(3)
    assert d.is_idle() is False            # pending work blocks idle
    d.set_pending(0)
    assert d.is_idle() is True


def test_compact_packs_and_preserves_sequences():
    cache = fragmented_cache()
    # snapshot logical contents per sequence (block tables copied)
    before_tables = {k: list(v) for k, v in cache._tables.items()}
    before_lengths = dict(cache._lengths)
    d = KVDefragmenter(cache, idle_after_s=0.0)
    rep = d.compact(force=True)
    assert rep.compacted is True and rep.after.external_fragmentation == 0.0
    assert rep.after.free_runs == 1        # one contiguous free tail
    # every live sequence still has same length + same number of blocks
    for seq_id, table in cache._tables.items():
        assert len(table) == len(before_tables[seq_id])
        assert cache.length(seq_id) == before_lengths[seq_id]
    # physical blocks are the lowest ids, no duplicates, free list consistent
    flat = [b for t in cache._tables.values() for b in t]
    assert sorted(flat) == list(range(len(flat)))
    assert sorted(cache._free) == list(range(len(flat), cache.num_blocks))
    assert rep.total_blocks if hasattr(rep, "total_blocks") else True
    # allocating after compaction still works
    cache.allocate("D", 8)
    assert cache.length("D") == 8


def test_payload_preservation_via_shadow_kv():
    # simulate KV tensor payloads keyed by physical block; apply remap; compare
    cache = fragmented_cache()
    payload: dict = {}
    for seq_id, table in cache._tables.items():
        for pos, blk in enumerate(table):
            payload[blk] = (seq_id, pos)
    d = KVDefragmenter(cache, idle_after_s=0.0)
    rep = d.compact(force=True)
    remap = rep.remap
    moved_payload = {}
    for blk, val in payload.items():
        moved_payload[remap.get(blk, blk)] = val
    # every sequence's payloads readable at its new blocks, in order
    for seq_id, table in cache._tables.items():
        for pos, blk in enumerate(table):
            assert moved_payload[blk] == (seq_id, pos), (seq_id, pos, blk)


def test_maybe_compact_gates_on_idle_and_threshold():
    now = [0.0]
    cache = fragmented_cache()
    d = KVDefragmenter(cache, idle_after_s=10.0, frag_threshold=0.05,
                       clock=lambda: now[0])
    r1 = d.maybe_compact()
    assert r1.compacted is False and "idle" in r1.reason
    now[0] += 20
    r2 = d.maybe_compact()
    assert r2.compacted is True
    # second call: nothing left to compact
    r3 = d.maybe_compact()
    assert r3.compacted is False
    assert d.compaction_count == 1


def test_below_threshold_skips():
    cache = PagedKVCache(num_blocks=8, block_size=4)
    cache.allocate("A", 8)   # single sequence, free tail contiguous -> frag 0
    d = KVDefragmenter(cache, idle_after_s=0.0, frag_threshold=0.25)
    rep = d.maybe_compact()
    assert rep.compacted is False and "below threshold" in rep.reason or "no fragmentation" in rep.reason


def test_full_cache_noop():
    cache = PagedKVCache(num_blocks=2, block_size=4)
    cache.allocate("A", 8)
    d = KVDefragmenter(cache, idle_after_s=0.0)
    rep = d.compact(force=True)
    assert rep.compacted is False
    assert cache.length("A") == 8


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
    print(f"ATLAS3-140 PASS: kv defragmenter ({len(tests)} tests)")
    print("ATLAS3_140_KV_DEFRAG_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
