"""Tests for chunked prefill scheduler (ATLAS3-063)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import chunked_prefill as cp  # noqa: E402


def test_config_validation():
    cfg = cp.ChunkConfig()
    assert cfg.chunk_size == 512 and cfg.max_batch_tokens == 2048
    assert cp.ChunkConfig(chunk_size=128, max_batch_tokens=512,
                          max_chunks_per_tick=2).max_chunks_per_tick == 2
    for kwargs in (
        {"chunk_size": 0}, {"chunk_size": -5}, {"chunk_size": 5000},
        {"max_batch_tokens": 0}, {"max_batch_tokens": -1},
        {"max_chunks_per_tick": 0}, {"max_chunks_per_tick": -2},
    ):
        with pytest.raises(cp.ChunkSchedulerError):
            cp.ChunkConfig(**kwargs)


def test_chunk_sequence_utility():
    assert cp.chunk_sequence([], 4) == []
    assert cp.chunk_sequence([1, 2, 3, 4, 5], 2) == [(1, 2), (3, 4), (5,)]
    chunks = cp.chunk_sequence(list(range(1100)), 512)
    assert [len(c) for c in chunks] == [512, 512, 76]
    assert sum((list(c) for c in chunks), []) == list(range(1100))
    with pytest.raises(cp.ChunkSchedulerError):
        cp.chunk_sequence([1, 2], 0)


def test_submit_and_request_validation():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=4, max_batch_tokens=8))
    req = sched.submit("a", [10, 11, 12], priority=2)
    assert req.prompt_len == 3 and req.priority == 2 and req.state == cp.STATE_PENDING
    assert req.remaining == 3 and req.progress() == 0.0
    counted = sched.submit("counted", 3)
    assert counted.tokens == (0, 1, 2)
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("a", [1])  # duplicate
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("", [1])
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("empty", [])
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("none", None)
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("badprio", [1], priority="high")
    with pytest.raises(cp.ChunkSchedulerError):
        sched.submit("zero", 0)
    with pytest.raises(cp.ChunkSchedulerError):
        sched.get("nope")


def test_single_long_prompt_512_chunks():
    sched = cp.PrefillScheduler()
    tokens = [f"t{i}" for i in range(1200)]
    sched.submit("long", tokens)
    assert sched.estimated_ticks() == 3
    batches = sched.run_all()
    assert len(batches) == 3
    sizes = [b[0].n_tokens for b in batches]
    assert sizes == [512, 512, 176]
    assert [b[0].kv_start for b in batches] == [0, 512, 1024]
    assert [b[0].start for b in batches] == [0, 512, 1024]
    assert [b[0].tick for b in batches] == [1, 2, 3]
    assert [b[0].is_last for b in batches] == [False, False, True]
    assert all(p.n_tokens <= 512 for b in batches for p in b)
    req = sched.get("long")
    assert req.state == cp.STATE_DONE and req.processed == 1200
    assert req.progress() == 1.0
    rebuilt = []
    for batch in batches:
        rebuilt.extend(batch[0].tokens_of(req))
    assert rebuilt == tokens
    assert sched.is_empty() and sched.remaining_tokens() == 0
    assert sched.next_batch() == []  # nothing left


def test_budget_shortens_chunk_across_requests():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=512, max_batch_tokens=600))
    sched.submit("a", list(range(800)))
    sched.submit("b", list(range(800)))
    batch1 = sched.next_batch()
    assert [(p.request_id, p.start, p.end, p.n_tokens) for p in batch1] == [
        ("a", 0, 512, 512), ("b", 0, 88, 88)]
    assert all(p.kv_start == p.start for p in batch1)
    assert sum(p.n_tokens for p in batch1) <= 600
    batches = sched.run_all()
    all_batches = [batch1] + batches
    for batch in all_batches:
        assert sum(p.n_tokens for p in batch) <= 600
    for rid in ("a", "b"):
        plans = [p for b in all_batches for p in b if p.request_id == rid]
        assert sum(p.n_tokens for p in plans) == 800
        # chunks stay contiguous and in order
        assert [p.start for p in plans] == sorted(p.start for p in plans)
        assert all(p.end - p.start <= 512 for p in plans)
    assert sched.estimated_ticks() == 0


def test_fair_round_robin_and_fifo_ties():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=100, max_batch_tokens=1000))
    sched.submit("a", list(range(250)))
    sched.submit("b", list(range(250)))
    b1 = sched.next_batch()
    assert [(p.request_id, p.start, p.end) for p in b1] == [("a", 0, 100), ("b", 0, 100)]
    b2 = sched.next_batch()
    assert [(p.request_id, p.start, p.end) for p in b2] == [("a", 100, 200), ("b", 100, 200)]
    b3 = sched.next_batch()
    assert [(p.request_id, p.start, p.end, p.is_last) for p in b3] == [
        ("a", 200, 250, True), ("b", 200, 250, True)]
    assert sched.is_empty()
    assert len(sched.batches) == 3


def test_priority_ordering_and_tail_reuse():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=64, max_batch_tokens=100))
    sched.submit("low", list(range(30)), priority=0)
    sched.submit("high", list(range(50)), priority=5)
    batch = sched.next_batch()
    # high first; low's 30 tokens fit in the remaining 36-token budget
    assert [(p.request_id, p.n_tokens, p.is_last) for p in batch] == [
        ("high", 50, True), ("low", 30, True)]
    assert sum(p.n_tokens for p in batch) <= 100
    assert sched.is_empty()
    assert len(sched.done_requests()) == 2

    # Even higher priority cannot break the 512 default cap per chunk.
    sched2 = cp.PrefillScheduler()
    sched2.submit("p", list(range(1000)), priority=9)
    plan = sched2.next_batch()[0]
    assert plan.n_tokens == 512 and plan.end == 512


def test_max_chunks_per_tick_and_small_budget():
    sched = cp.PrefillScheduler(cp.ChunkConfig(
        chunk_size=8, max_batch_tokens=64, max_chunks_per_tick=1))
    sched.submit("a", list(range(16)))
    sched.submit("b", list(range(8)))
    b1 = sched.next_batch()
    assert len(b1) == 1 and b1[0].request_id == "a" and b1[0].n_tokens == 8
    b2 = sched.next_batch()
    assert len(b2) == 1 and b2[0].request_id == "b"

    tiny = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=512, max_batch_tokens=100))
    tiny.submit("x", list(range(250)))
    sizes = []
    while not tiny.is_empty():
        sizes.extend(p.n_tokens for p in tiny.next_batch())
    assert sizes == [100, 100, 50]
    assert all(s <= 512 for s in sizes)


def test_cancel_behaviour_and_stats():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=4, max_batch_tokens=8))
    sched.submit("a", list(range(4)))
    sched.submit("b", list(range(8)))
    batch = sched.next_batch()
    assert [p.request_id for p in batch] == ["a", "b"]
    sched.cancel("b")
    assert sched.get("b").state == cp.STATE_CANCELLED
    assert [r.request_id for r in sched.active_requests()] == []
    assert sched.next_batch() == []
    with pytest.raises(cp.ChunkSchedulerError):
        sched.cancel("a")  # already done
    with pytest.raises(cp.ChunkSchedulerError):
        sched.cancel("missing")

    sched2 = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=4, max_batch_tokens=8))
    sched2.submit("c", list(range(10)))
    sched2.next_batch()
    sched2.cancel("c")
    assert sched2.is_empty()
    stats = sched2.stats()
    assert stats["total_requests"] == 1 and stats["active"] == 0
    assert stats["remaining_tokens"] == 0 and stats["chunk_size"] == 4
    assert stats["tick"] == 1


def test_estimated_ticks_and_mixed_requests():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=4, max_batch_tokens=8))
    sched.submit("short", [1, 2])
    sched.submit("long", list(range(10)))
    # per_tick_chunks = 8//4 = 2; total chunks = 1 + 3 = 4 -> 2 ticks;
    # max per-request = 3 -> estimate 3
    assert sched.estimated_ticks() == 3
    batches = sched.run_all()
    assert len(batches) == 3
    for batch in batches:
        assert sum(p.n_tokens for p in batch) <= 8
    assert sched.estimated_ticks() == 0
    assert sched.is_empty()
    # done order: short completes on its first chunk
    assert sched.done_requests()[0].request_id in ("short", "long")


def test_run_all_respects_max_ticks():
    sched = cp.PrefillScheduler(cp.ChunkConfig(chunk_size=2, max_batch_tokens=4))
    sched.submit("a", list(range(10)))
    with pytest.raises(cp.ChunkSchedulerError):
        sched.run_all(max_ticks=2)
