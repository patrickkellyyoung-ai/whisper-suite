# ATLAS-207: greedy / LPT dual-GPU + CPU placement planner tests.
#
# Acceptance: valid plans for CPU-only, single-GPU, dual-GPU, and hybrid
# offload, respecting per-device caps - plus LPT balancing vs greedy
# contiguity, pinned embedding/LM-head accounting, shape-derived costs
# via vram_planner, and explicit errors. Pure arithmetic, no GPU needed.
#
# Run: python tests/test_placement_atlas207.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.memory.placement import (  # noqa: E402
    Device,
    LayerCost,
    PlacementError,
    layers_from_shape,
    plan_placement,
)
from atlas.memory.vram_planner import ModelShape  # noqa: E402

MB = 1024 * 1024


def costs(sizes, kv=0):
    return [LayerCost(layer=i, weights_bytes=s, kv_bytes=kv) for i, s in enumerate(sizes)]


def check_plan(plan, devices):
    assert plan.valid(), plan.to_dict()
    assert set(plan.assignments) == {d.name for d in devices}
    all_layers = sorted(l for ls in plan.assignments.values() for l in ls)
    assert all_layers == list(range(len(all_layers)))
    for name, used in plan.used_bytes.items():
        dev = next(d for d in devices if d.name == name)
        assert used <= dev.usable_bytes, (name, used, dev.usable_bytes)


# --------------------------------------------------------------------------
def test_cpu_only_and_single_gpu():
    layers = costs([100, 100, 100, 100])
    cpu = [Device("cpu", 10_000)]
    plan = plan_placement(layers, cpu)
    check_plan(plan, cpu)
    assert plan.layers_on("cpu") == [0, 1, 2, 3] and plan.transfers() == 0
    assert plan.used_bytes["cpu"] == 400

    gpu = [Device("cuda:0", 10_000)]
    plan = plan_placement(layers, gpu, embed_bytes=50, head_bytes=30)
    check_plan(plan, gpu)
    assert plan.layers_on("cuda:0") == [0, 1, 2, 3]
    assert plan.used_bytes["cuda:0"] == 480  # 400 layers + 50 embed + 30 head
    assert plan.embed_device == "cuda:0" and plan.head_device == "cuda:0"


# --------------------------------------------------------------------------
def test_dual_gpu_greedy_contiguous_split():
    layers = costs([300, 300, 300, 300])
    devices = [Device("cuda:0", 700), Device("cuda:1", 700), Device("cpu", 10_000)]
    plan = plan_placement(layers, devices, strategy="greedy")
    check_plan(plan, devices)
    assert plan.layers_on("cuda:0") == [0, 1]
    assert plan.layers_on("cuda:1") == [2, 3]
    assert plan.layers_on("cpu") == []
    assert plan.transfers() == 1

    # Reserve shrinks usable capacity and moves the boundary.
    devices2 = [Device("cuda:0", 1000, reserve_bytes=500), Device("cuda:1", 700),
                Device("cpu", 10_000)]
    plan2 = plan_placement(layers, devices2, strategy="greedy")
    check_plan(plan2, devices2)
    assert plan2.layers_on("cuda:0") == [0]  # only 500 usable
    assert plan2.layers_on("cuda:1") == [1, 2]
    assert plan2.layers_on("cpu") == [3]


# --------------------------------------------------------------------------
def test_hybrid_offload_and_kv_bytes_count():
    layers = costs([100] * 6, kv=50)  # 150/layer incl KV
    devices = [Device("cuda:0", 320), Device("cuda:1", 320), Device("cpu", 10_000)]
    plan = plan_placement(layers, devices, embed_bytes=20, head_bytes=20)
    check_plan(plan, devices)
    # cuda:0: embed 20 + 2 layers (300) = 320 exact; cuda:1: 2 layers + head 20.
    assert plan.layers_on("cuda:0") == [0, 1]
    assert plan.layers_on("cuda:1") == [2, 3]
    assert plan.layers_on("cpu") == [4, 5]
    assert plan.head_device == "cpu"  # last hosting device, head fits there
    assert plan.used_bytes["cuda:1"] == 300
    assert plan.transfers() == 2


# --------------------------------------------------------------------------
def test_lpt_balances_better_than_greedy():
    sizes = [10, 9, 8, 7, 6, 5]
    devices = [Device("cuda:0", 20), Device("cuda:1", 20), Device("cpu", 20)]
    greedy = plan_placement(costs(sizes), devices, strategy="greedy")
    check_plan(greedy, devices)
    assert greedy.max_used_bytes() == 19  # cuda:0 gets [10, 9]

    lpt = plan_placement(costs(sizes), devices, strategy="lpt")
    check_plan(lpt, devices)
    assert lpt.max_used_bytes() == 15, lpt.to_dict()  # perfectly balanced 15/15/15
    assert sorted(lpt.used_bytes.values()) == [15, 15, 15]
    for ls in lpt.assignments.values():
        assert ls == sorted(ls), "per-device layers in execution order"
    assert lpt.transfers() > greedy.transfers(), "LPT trades transfers for balance"


# --------------------------------------------------------------------------
def test_pinned_embed_and_head_accounting():
    layers = costs([400, 400])
    devices = [Device("cuda:0", 900), Device("cuda:1", 900)]
    plan = plan_placement(layers, devices, strategy="greedy", embed_bytes=200, head_bytes=100)
    check_plan(plan, devices)
    # embed 200 on cuda:0 leaves 700 -> layer0 fits, layer1 spills;
    # head lands on cuda:1 (last hosting) -> 400+100.
    assert plan.layers_on("cuda:0") == [0] and plan.layers_on("cuda:1") == [1]
    assert plan.used_bytes == {"cuda:0": 600, "cuda:1": 500}
    d = plan.to_dict()
    assert d["embed"] == {"device": "cuda:0", "bytes": 200}
    assert d["head"] == {"device": "cuda:1", "bytes": 100}
    assert d["remaining_bytes"] == {"cuda:0": 300, "cuda:1": 400}

    # Embedding alone exceeding the first device is an explicit error.
    try:
        plan_placement(layers, devices, embed_bytes=901)
    except PlacementError as exc:
        assert "embedding" in str(exc)
    else:
        raise AssertionError("oversized embedding did not raise")


# --------------------------------------------------------------------------
def test_errors_and_shape_integration():
    layers = costs([100, 100])
    for make in (
        lambda: plan_placement(layers, []),
        lambda: plan_placement(layers, [Device("cuda:0", 1000), Device("cuda:0", 1000)]),
        lambda: plan_placement(layers, [Device("cpu", 1000)], strategy="round-robin"),
        lambda: plan_placement([LayerCost(0, 5000)], [Device("cuda:0", 1000), Device("cpu", 1000)]),
        lambda: plan_placement([LayerCost(1, 10)], [Device("cpu", 1000)]),  # gap: no layer 0
        lambda: Device("cuda:0", 100, reserve_bytes=101),
        lambda: LayerCost(0, -1),
    ):
        try:
            make()
        except PlacementError:
            pass
        else:
            raise AssertionError("expected PlacementError")

    # Shape-derived costs via the real vram_planner arithmetic.
    shape = ModelShape(num_layers=4, hidden_size=256, intermediate_size=512,
                       num_heads=8, num_kv_heads=2, vocab_size=1000)
    layer_costs, embed_b, head_b = layers_from_shape(shape, "F16", ctx_len=128)
    assert len(layer_costs) == 4 and all(c.weights_bytes > 0 and c.kv_bytes > 0 for c in layer_costs)
    assert embed_b == 1000 * 256 * 2 and head_b > 0

    devices = [Device("cuda:0", 8 * MB), Device("cuda:1", 8 * MB), Device("cpu", 64 * MB)]
    plan = plan_placement(layer_costs, devices, embed_bytes=embed_b, head_bytes=head_b)
    check_plan(plan, devices)
    assert plan.valid()
    print(f"  shape plan: {plan.to_dict()['assignments']} used={plan.used_bytes} "
          f"transfers={plan.transfers()}")


test_cpu_only_and_single_gpu()
test_dual_gpu_greedy_contiguous_split()
test_hybrid_offload_and_kv_bytes_count()
test_lpt_balances_better_than_greedy()
test_pinned_embed_and_head_accounting()
test_errors_and_shape_integration()

print("ATLAS-207 PASS: greedy + LPT placement valid for cpu-only/single/dual/hybrid; caps, pins, transfers honoured")
print("ATLAS207_PLACEMENT_OK")
