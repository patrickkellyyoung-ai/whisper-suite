"""SILICON-096 acceptance: continuous batching scheduler + paged KV.

Run: python tests/silicon/test_silicon_096_continuous_batch.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.continuous_batch import (  # noqa: E402
    BatchRequest, ContinuousBatchScheduler, KVFullError, PagedKVCache,
    SchedulerError,
)


def inc_step(seqs):
    return [s.tokens[-1] + 1 for s in seqs]


def test_kv_allocate_append_free():
    kv = PagedKVCache(num_blocks=8, block_size=4)
    table = kv.allocate("s1", 5)
    assert len(table) == 2 and kv.length("s1") == 5
    kv.append_token("s1")
    kv.append_token("s1")
    assert kv.length("s1") == 7 and len(kv.block_table("s1")) == 2
    kv.append_token("s1")                      # len 8: exactly fills block 2
    assert len(kv.block_table("s1")) == 2
    kv.append_token("s1")                      # len 9: crosses into 3rd block
    assert len(kv.block_table("s1")) == 3 and kv.length("s1") == 9
    kv.free("s1")
    assert kv.stats()["free_blocks"] == 8 and kv.block_table("s1") == []
    kv.free("s1")                              # double free is a no-op here


def test_kv_full_raises():
    kv = PagedKVCache(num_blocks=2, block_size=4)
    kv.allocate("a", 8)
    try:
        kv.allocate("b", 1)
    except KVFullError:
        pass
    else:
        raise AssertionError("expected KVFullError")


def test_basic_decode_to_length():
    sched = ContinuousBatchScheduler(max_seqs=4, kv_blocks=64, block_size=16)
    req = BatchRequest("r1", (10, 20), max_new_tokens=4)
    out = sched.run([req], step_fn=inc_step)
    assert out["r1"].output_tokens == [21, 22, 23, 24]
    assert out["r1"].finish_reason == "length"
    assert sched.kv.stats()["free_blocks"] == 64   # all KV freed at the end


def test_eos_stop_early():
    sched = ContinuousBatchScheduler(max_seqs=4, kv_blocks=64)
    req = BatchRequest("r1", (5,), max_new_tokens=100, eos_token_id=8)
    out = sched.run([req], step_fn=inc_step)
    assert out["r1"].output_tokens == [6, 7, 8]
    assert out["r1"].finish_reason == "stop"


def test_concurrency_cap_and_continuous_admission():
    sched = ContinuousBatchScheduler(max_seqs=5, max_batch_tokens=512,
                                     kv_blocks=4096, block_size=16)
    reqs = [BatchRequest(f"r{i}", (i,), max_new_tokens=6) for i in range(12)]
    out = sched.run(reqs, step_fn=inc_step)
    assert len(out) == 12
    assert sched.stats["peak_concurrent"] <= 5
    assert sched.stats["peak_concurrent"] == 5
    assert sched.stats["generated_tokens"] == 12 * 6
    assert sched.stats["admitted"] == 12 and sched.stats["finished"] == 12
    assert sched.kv.stats()["free_blocks"] == 4096
    for i in range(12):
        assert out[f"r{i}"].output_tokens == [i + 1, i + 2, i + 3, i + 4, i + 5, i + 6]


def test_chunked_prefill_budget():
    sched = ContinuousBatchScheduler(max_seqs=2, max_batch_tokens=4,
                                     kv_blocks=256, block_size=16)
    req = BatchRequest("big", tuple(range(10)), max_new_tokens=2)
    out = sched.run([req], step_fn=inc_step)
    assert out["big"].output_tokens == [10, 11]
    # prefill of 10 tokens at 4/step takes 3 steps, then 2 decode steps
    assert sched.stats["steps"] >= 5


def test_kv_pressure_defers_admission(monkeypatch=None):
    # tiny KV: only 2 prompts fit at once; the rest wait for slots
    sched = ContinuousBatchScheduler(max_seqs=8, max_batch_tokens=64,
                                     kv_blocks=4, block_size=8)
    reqs = [BatchRequest(f"r{i}", tuple(range(8)), max_new_tokens=2)
            for i in range(4)]
    out = sched.run(reqs, step_fn=inc_step)
    assert len(out) == 4 and all(len(v.output_tokens) == 2 for v in out.values())
    assert sched.kv.stats()["free_blocks"] == 4


def test_deadlock_config_raises():
    # a single prompt larger than the whole KV cache can never be admitted
    sched = ContinuousBatchScheduler(max_seqs=2, kv_blocks=1, block_size=4)
    req = BatchRequest("huge", tuple(range(100)), max_new_tokens=1)
    try:
        sched.run([req], step_fn=inc_step)
    except SchedulerError:
        pass
    else:
        raise AssertionError("expected SchedulerError for unadmittable prompt")


def test_duplicate_ids_and_step_mismatch():
    sched = ContinuousBatchScheduler(kv_blocks=64)
    dup = [BatchRequest("x", (1,)), BatchRequest("x", (1,))]
    try:
        sched.run(dup, step_fn=inc_step)
    except SchedulerError:
        pass
    else:
        raise AssertionError("expected SchedulerError for duplicate ids")
    sched2 = ContinuousBatchScheduler(kv_blocks=64)
    try:
        sched2.run([BatchRequest("y", (1,), max_new_tokens=2)],
                   step_fn=lambda seqs: [])
    except SchedulerError:
        pass
    else:
        raise AssertionError("expected SchedulerError on step_fn arity mismatch")


def test_zero_new_tokens():
    sched = ContinuousBatchScheduler(kv_blocks=64)
    out = sched.run([BatchRequest("z", (1, 2, 3), max_new_tokens=0)],
                    step_fn=inc_step)
    assert out["z"].output_tokens == [] and out["z"].finish_reason == "length"
    assert sched.kv.stats()["free_blocks"] == 64


def test_gpu_bridge_live():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert drv is not None and "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-096 PASS: continuous batching ({len(tests)} tests) - "
          "5+ slots, paged KV, chunked prefill")
    print("SILICON096_CONTINUOUS_BATCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
