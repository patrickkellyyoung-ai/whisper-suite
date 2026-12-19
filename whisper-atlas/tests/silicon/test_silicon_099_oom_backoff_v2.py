"""SILICON-099 acceptance: layer-offload optimizer & 4-step OOM backoff.

Run: python tests/silicon/test_silicon_099_oom_backoff_v2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.oom_backoff_v2 import (  # noqa: E402
    BackoffController, DeviceInfo, LayerSpec, OOMBackoffExhausted,
    SimulatedOOM, execute_plan_allocations, plan_layers, probe_devices,
)

MB = 1024 * 1024


def fake_devices():
    return [
        DeviceInfo("cuda:0", 1000 * MB, 1000 * MB, "cuda"),
        DeviceInfo("cuda:1", 1000 * MB, 1000 * MB, "cuda"),
        DeviceInfo("cpu", 100000 * MB, 100000 * MB, "cpu"),
    ]


def layers(n, each_mb=100):
    return [LayerSpec(i, each_mb * MB) for i in range(n)]


def test_probe_live_devices():
    devs = probe_devices()
    assert any(d.kind == "cpu" for d in devs)
    cudas = [d for d in devs if d.kind == "cuda"]
    assert len(cudas) == torch.cuda.device_count() >= 1
    for d in cudas:
        assert d.total_bytes > 0 and 0 < d.free_bytes <= d.total_bytes
    print("devices:", [(d.name, d.free_bytes // MB) for d in devs])


def test_sequential_fill_and_spill():
    plan = plan_layers(layers(25), fake_devices(), reserve_ratio=0.1)
    # cuda:0 usable 900MB -> 9 layers; cuda:1 -> 9; rest spill (7)
    assert plan.layers_on("cuda:0") == list(range(9))
    assert plan.layers_on("cuda:1") == list(range(9, 18))
    assert plan.spilled_to_cpu == list(range(18, 25))
    plan.assert_within_budgets({"cuda:0": 900 * MB, "cuda:1": 900 * MB})


def test_balanced_spreads_layers():
    plan = plan_layers(layers(18), fake_devices(), reserve_ratio=0.0, balanced=True)
    assert plan.spilled_to_cpu == []
    assert len(plan.layers_on("cuda:0")) >= 8 and len(plan.layers_on("cuda:1")) >= 8
    assert sorted(plan.layers_on("cuda:0") + plan.layers_on("cuda:1")) == list(range(18))


def test_oversize_layer_spills():
    big = [LayerSpec(0, 5000 * MB)] + layers(2)
    big[1].__class__  # noqa - keep linters quiet about construction below
    ls = [LayerSpec(0, 5000 * MB), LayerSpec(1, 100 * MB), LayerSpec(2, 100 * MB)]
    plan = plan_layers(ls, fake_devices(), reserve_ratio=0.1)
    assert 0 in plan.spilled_to_cpu
    assert plan.layers_on("cuda:0") == [1, 2]


def test_plan_validation_errors():
    try:
        plan_layers([LayerSpec(0, 1), LayerSpec(0, 1)], fake_devices())
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for duplicate layers")
    try:
        plan_layers(layers(1), fake_devices(), reserve_ratio=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for reserve_ratio")


def test_backoff_succeeds_at_step1():
    plan = plan_layers(layers(4), fake_devices())
    calls = []

    def attempt(p, kv):
        calls.append((dict(p.assignments), kv))

    ctl = BackoffController(attempt)
    out = ctl.run(plan, kv_bytes=100)
    assert out.assignments == plan.assignments
    assert len(ctl.events) == 1 and ctl.events[0].step == 1 and ctl.events[0].ok


def test_backoff_spills_at_step2():
    plan = plan_layers(layers(18), fake_devices(), reserve_ratio=0.0)
    state = {"n": 0}

    def attempt(p, kv):
        state["n"] += 1
        if state["n"] == 1:
            raise SimulatedOOM("cuda:1 out of memory")

    ctl = BackoffController(attempt, spill_layers_per_step=2)
    out = ctl.run(plan)
    assert [e.step for e in ctl.events] == [1, 2]
    assert ctl.events[1].action == "spill_to_cpu" and ctl.events[1].ok
    # last 2 layers moved to CPU
    assert out.spilled_to_cpu == [16, 17], out.assignments


def test_backoff_halves_kv_at_step3():
    plan = plan_layers(layers(4), fake_devices())
    seen_kv = []

    def attempt(p, kv):
        seen_kv.append(kv)
        if kv > 25:
            raise SimulatedOOM("kv too large")

    ctl = BackoffController(attempt)
    ctl.run(plan, kv_bytes=100)
    # steps: 100 (attempt), 100 (spill), 50 (halve), 25 (halve+spill) -> ok
    assert seen_kv == [100, 100, 50, 25], seen_kv
    assert ctl.events[2].action == "halve_kv" and ctl.events[3].ok


def test_backoff_exhausts_after_4_steps():
    plan = plan_layers(layers(6), fake_devices())

    def attempt(p, kv):
        raise SimulatedOOM("always")

    ctl = BackoffController(attempt, spill_layers_per_step=1)
    try:
        ctl.run(plan, kv_bytes=64)
    except OOMBackoffExhausted as e:
        assert len(e.events) == 4
        assert [ev.step for ev in e.events] == [1, 2, 3, 4]
        assert all(not ev.ok for ev in e.events)
    else:
        raise AssertionError("expected OOMBackoffExhausted")


def test_backoff_non_oom_propagates():
    plan = plan_layers(layers(2), fake_devices())

    def attempt(p, kv):
        raise RuntimeError("disk on fire")

    ctl = BackoffController(attempt)
    try:
        ctl.run(plan)
    except RuntimeError as e:
        assert "disk on fire" in str(e)
    else:
        raise AssertionError("expected RuntimeError propagation")


def test_live_plan_executes_on_gpus():
    devs = probe_devices()
    assert torch.cuda.is_available()
    # small layers that comfortably fit both GPUs (with balancing)
    ls = [LayerSpec(i, 1 * MB) for i in range(4)]
    plan = plan_layers(ls, devs, reserve_ratio=0.1, balanced=True)
    handles = execute_plan_allocations(plan, devs)
    try:
        n_tensors = sum(len(v) for v in handles.values())
        assert n_tensors == 4
        for dev, tensors in handles.items():
            for t in tensors:
                assert str(t.device) == dev, (t.device, dev)
    finally:
        del handles
        torch.cuda.empty_cache()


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
    print(f"WHISP-SILICON-099 PASS: oom backoff v2 ({len(tests)} tests)")
    print("SILICON099_OOM_BACKOFF_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
