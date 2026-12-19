"""ATLAS3-125 acceptance: continuous batching queue & admission controller.

Run: python tests/silicon/test_cont_batch_queue_125.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.native.perf.cont_batch_queue import (  # noqa: E402
    AdmissionError, BatchQueueController, QueueFullError, QueuedRequest,
)


def inc_step(reqs):
    out = []
    for r in reqs:
        last = r.output_tokens[-1] if r.output_tokens else (r.prompt_tokens[-1] if r.prompt_tokens else 0)
        out.append(last + 1)
    return out


def req(rid, prompt=(1,), n=3, prio=0, eos=None):
    return QueuedRequest(id=rid, prompt_tokens=tuple(prompt),
                         max_new_tokens=n, priority=prio, eos_token_id=eos)


def test_basic_run_to_completion():
    ctl = BatchQueueController(inc_step, max_seqs=4, kv_blocks=256)
    ctl.submit(req("r1", prompt=(10, 20), n=3))
    done = ctl.run_until_idle()
    assert done["r1"].output_tokens == [21, 22, 23]
    assert done["r1"].finish_reason == "length"
    st = ctl.stats_dict()
    assert st["submitted"] == st["admitted"] == st["finished"] == 1
    assert st["kv_free_blocks"] == 256  # reservation released


def test_concurrency_cap_and_continuous_admission():
    ctl = BatchQueueController(inc_step, max_seqs=3, kv_blocks=4096)
    for i in range(9):
        ctl.submit(req(f"r{i}", prompt=(i,), n=4))
    reports = []
    while ctl.waiting or ctl.running:
        reports.append(ctl.step())
    assert ctl.stats.peak_concurrent == 3
    assert ctl.stats.finished == 9
    assert ctl.stats.generated_tokens == 36
    # continuous: later steps keep admitting as slots free
    assert any(rep["admitted"] for rep in reports[1:])


def test_eos_stop_early():
    ctl = BatchQueueController(inc_step, max_seqs=4, kv_blocks=256)
    ctl.submit(req("e", prompt=(5,), n=100, eos=8))
    done = ctl.run_until_idle()
    assert done["e"].output_tokens == [6, 7, 8]
    assert done["e"].finish_reason == "stop"


def test_priority_admission_order():
    ctl = BatchQueueController(inc_step, max_seqs=1, kv_blocks=4096)
    ctl.submit(req("low", n=2, prio=0))
    ctl.submit(req("high", n=2, prio=10))
    ctl.submit(req("mid", n=2, prio=5))
    assert ctl.pending_ids() == ["high", "mid", "low"]
    rep = ctl.step()
    assert rep["admitted"] == ["high"]


def test_backpressure_queue_full():
    ctl = BatchQueueController(inc_step, max_seqs=2, max_waiting=2, kv_blocks=4096)
    ctl.submit(req("a")); ctl.submit(req("b"))
    try:
        ctl.submit(req("c"))
    except QueueFullError:
        pass
    else:
        raise AssertionError("expected QueueFullError")
    assert ctl.stats.rejected_full == 1
    assert ctl.pending_ids() == ["a", "b"]  # unchanged


def test_kv_pressure_defers_admission():
    # only ~3 prompts fit (each needs prompt+gen blocks at block_size 16)
    ctl = BatchQueueController(inc_step, max_seqs=8, kv_blocks=3, block_size=16)
    for i in range(5):
        ctl.submit(req(f"r{i}", prompt=tuple(range(8)), n=2))  # total 10 -> 1 block each
    rep = ctl.step()
    assert len(rep["admitted"]) == 3        # KV-capped, not seq-capped
    assert len(ctl.pending_ids()) == 2
    done = ctl.run_until_idle()
    assert len(done) == 5
    assert ctl.stats_dict()["kv_free_blocks"] == 3


def test_deadlock_unadmittable_prompt_raises():
    ctl = BatchQueueController(inc_step, kv_blocks=1, block_size=4)
    ctl.submit(req("huge", prompt=tuple(range(100)), n=1))
    try:
        ctl.run_until_idle()
    except AdmissionError as e:
        assert "deadlock" in str(e)
    else:
        raise AssertionError("expected AdmissionError")


def test_duplicate_and_cancel():
    ctl = BatchQueueController(inc_step, kv_blocks=256)
    ctl.submit(req("x"))
    try:
        ctl.submit(req("x"))
    except AdmissionError:
        pass
    else:
        raise AssertionError("expected duplicate rejection")
    assert ctl.cancel("x") is True
    assert ctl.cancel("x") is False
    ctl.submit(req("x"))  # id reusable after cancel
    assert ctl.pending_ids() == ["x"]


def test_zero_new_tokens_finishes_on_admit():
    ctl = BatchQueueController(inc_step, kv_blocks=256)
    ctl.submit(req("z", prompt=(1, 2), n=0))
    done = ctl.run_until_idle()
    assert done["z"].output_tokens == [] and done["z"].finish_reason == "length"
    assert ctl.stats.generated_tokens == 0


def test_step_fn_arity_mismatch_raises():
    ctl = BatchQueueController(lambda reqs: [], kv_blocks=256)
    ctl.submit(req("m", n=2))
    try:
        ctl.run_until_idle()
    except AdmissionError:
        pass
    else:
        raise AssertionError("expected AdmissionError on arity mismatch")


def test_wait_tracking_with_fake_clock():
    now = [1000.0]
    ctl = BatchQueueController(inc_step, max_seqs=1, kv_blocks=4096,
                               clock=lambda: now[0])
    a = req("a", n=2); a.submitted_at = now[0]
    b = req("b", n=2); b.submitted_at = now[0] + 5
    ctl.submit(a); ctl.submit(b)
    now[0] = 1010.0
    ctl.step()          # admits a (wait 10)
    now[0] = 1030.0
    ctl.run_until_idle()
    st = ctl.stats_dict()
    assert st["admitted"] == 2
    assert st["max_wait_seconds"] >= 20.0  # b waited from 1005 to >=1025
    assert st["mean_wait_seconds"] > 0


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
    print(f"ATLAS3-125 PASS: cont batch queue ({len(tests)} tests)")
    print("ATLAS3_125_CONT_BATCH_QUEUE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
