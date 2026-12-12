# ATLAS-403: hybrid offload planner tests.
#
# Acceptance: valid plans for 6GB, 12GB, and 33GB models on 2x 6GB GPUs
# (RTX 3050 class), with KV-cache and scratch headroom reserved before
# layer assignment. Optimality of the contiguous split is verified by
# brute-force enumeration in the test itself.
#
# Run: python tests/test_hybrid_planner.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.memory.placement import Device, LayerCost, plan_placement  # noqa: E402
from atlas.memory.vram_planner import ModelShape  # noqa: E402
from atlas.offload.hybrid_planner import (  # noqa: ELet402
    GpuBudget,
    HybridPlacementError,
    plan_for_model,
    plan_hybrid_offload,
)

GB = 1024 * 1024 * 1024
MB = 1024 * 1024
RTX3050 = 6 * GB  # nominal 6GB card


def layers_of(total_bytes: int, n: int = 32, kv_per_layer: int = 0):
    per = total_bytes // n
    return [LayerCost(layer=i, weights_bytes=per, kv_bytes=kv_per_layer) for i in range(n)]


def check_caps(plan, gpus, cpu_ram, scratch):
    assert plan.valid()
    usable = {}
    for g in gpus:
        usable[g.name] = g.total_bytes - g.reserve_bytes - scratch
    usable["cpu"] = cpu_ram
    for name, used in plan.placement.used_bytes.items():
        assert used <= usable[name], (name, used, usable[name])
    assigned = sorted(l for ls in plan.assignments.values() for l in ls)
    assert assigned == list(range(len(assigned)))


# --------------------------------------------------------------------------
def test_6gb_model_fits_dual_gpu_with_cpu_spare():
    layers = layers_of(6 * GB, n=32, kv_per_layer=2 * MB)
    gpus = [GpuBudget("cuda:0", RTX3050, 256 * MB), GpuBudget("cuda:1", RTX3050, 256 * MB)]
    plan = plan_hybrid_offload(layers, gpus=gpus, cpu_ram_bytes=32 * GB,
                               scratch_reserve_bytes=256 * MB,
                               embed_bytes=64 * MB, head_bytes=64 * MB)
    check_caps(plan, gpus, 32 * GB, 256 * MB)
    assert plan.layers_on("cuda:0") and plan.layers_on("cuda:1")
    assert plan.placement.used_bytes["cuda:0"] <= RTX3050 - 256 * MB - 256 * MB
    print(f"  6GB plan splits={plan.splits} used={plan.placement.used_bytes} "
          f"utils={ {k: round(v,3) for k,v in plan.utilizations.items()} }")


def test_12gb_and_33gb_models_spill_to_cpu_validly():
    gpus = [GpuBudget("cuda:0", RTX3050), GpuBudget("cuda:1", RTX3050)]
    for total_gb in (12, 33):
        layers = layers_of(total_gb * GB, n=32, kv_per_layer=4 * MB)
        plan = plan_hybrid_offload(layers, gpus=gpus, cpu_ram_bytes=64 * GB,
                                   scratch_reserve_bytes=128 * MB)
        check_caps(plan, gpus, 64 * GB, 128 * MB)
        assert plan.layers_on("cuda:0"), f"{total_gb}GB: cuda:0 empty"
        assert plan.layers_on("cuda:1"), f"{total_gb}GB: cuda:1 empty"
        if total_gb >= 33:
            assert plan.layers_on("cpu"), "33GB model must spill to CPU"
        print(f"  {total_gb}GB plan splits={plan.splits} cpu_layers={len(plan.layers_on('cpu'))}")


def test_optimality_against_brute_force_and_greedy():
    # Uniform layers: greedy fills cuda:0 to the brim (util 1.0) while
    # the optimal split balances utilization across all three devices.
    layers = layers_of(3000 * MB, n=30)  # 100MB per layer
    gpus = [GpuBudget("cuda:0", 1200 * MB), GpuBudget("cuda:1", 1200 * MB)]
    plan = plan_hybrid_offload(layers, gpus=gpus, cpu_ram_bytes=1200 * MB,
                               scratch_reserve_bytes=0)
    check_caps(plan, gpus, 1200 * MB, 0)
    greedy = plan_placement(layers,
                            [Device("cuda:0", 1200 * MB), Device("cuda:1", 1200 * MB),
                             Device("cpu", 1200 * MB)], strategy="greedy")
    # Optimal maximizes GPU-resident layers (24 of 30 fit across the
    # two 1200MB GPUs, 12+12 exactly at cap - the brute-force check
    # below proves no feasible split beats this objective).
    assert len(plan.layers_on("cuda:0")) + len(plan.layers_on("cuda:1")) == 24
    assert plan.utilizations["cuda:0"] <= greedy.used_bytes["cuda:0"] / (1200 * MB)

    # Independent brute-force over the same objective:
    # (cpu_layers, max gpu utilization, cuts).
    sizes = [c.total_bytes for c in layers]
    caps = (1200 * MB, 1200 * MB, 1200 * MB)
    best = None
    n = len(sizes)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    for a in range(n + 1):
        for b in range(a, n + 1):
            segs = (prefix[a], prefix[b] - prefix[a], prefix[n] - prefix[b])
            if all(s <= c for s, c in zip(segs, caps)):
                gpu_max = max(segs[0] / caps[0], segs[1] / caps[1])
                score = (n - b, gpu_max, (a, b))
                if best is None or score < best:
                    best = score
    assert best is not None and best[0] == len(plan.layers_on("cpu"))
    gpu_utils = [plan.utilizations["cuda:0"], plan.utilizations["cuda:1"]]
    assert abs(max(gpu_utils) - best[1]) < 1e-12, (plan.utilizations, best)


def test_cpu_only_and_single_gpu_modes():
    layers = layers_of(500 * MB, n=10)
    cpu_only = plan_hybrid_offload(layers, gpus=[], cpu_ram_bytes=4 * GB, scratch_reserve_bytes=0)
    assert cpu_only.layers_on("cpu") == list(range(10)) and cpu_only.valid()
    assert cpu_only.device_names == ("cpu",)

    one_gpu = plan_hybrid_offload(layers, gpus=[GpuBudget("cuda:0", 300 * MB)],
                                  cpu_ram_bytes=4 * GB, scratch_reserve_bytes=0)
    check_caps(one_gpu, [GpuBudget("cuda:0", 300 * MB)], 4 * GB, 0)
    # 50MB layers, 300MB GPU: maximize GPU residency -> 6 on GPU, 4 spill.
    assert one_gpu.layers_on("cuda:0") == list(range(6))
    assert one_gpu.layers_on("cpu") == list(range(6, 10))


def test_infeasible_and_invalid_inputs():
    layers = layers_of(10 * GB, n=10)
    try:
        plan_hybrid_offload(layers, gpus=[GpuBudget("cuda:0", GB)], cpu_ram_bytes=GB,
                            scratch_reserve_bytes=0)
    except HybridPlacementError as exc:
        assert "no feasible split" in str(exc)
    else:
        raise AssertionError("oversized model produced a plan")

    for make in (
        lambda: plan_hybrid_offload(layers, gpus=[GpuBudget("cuda:0", GB)] * 3, cpu_ram_bytes=GB),
        lambda: GpuBudget("cuda:0", 100, reserve_bytes=101),
        lambda: plan_hybrid_offload(layers, gpus=[], cpu_ram_bytes=0),
        lambda: plan_hybrid_offload(layers, gpus=[], cpu_ram_bytes=GB, safety_margin_fraction=1.5),
        lambda: plan_hybrid_offload([LayerCost(2, 10)], gpus=[], cpu_ram_bytes=GB),
    ):
        try:
            make()
        except HybridPlacementError:
            pass
        else:
            raise AssertionError("expected HybridPlacementError")


def test_plan_for_real_model_shape():
    shape = ModelShape(num_layers=32, hidden_size=2048, intermediate_size=5504,
                       num_heads=32, num_kv_heads=8, vocab_size=32000)
    plan = plan_for_model(shape, "F16", ctx_len=2048,
                          gpu_totals_bytes=(RTX3050, RTX3050),
                          gpu_reserve_bytes=256 * MB,
                          cpu_ram_bytes=32 * GB,
                          scratch_reserve_bytes=256 * MB)
    assert plan.valid()
    assigned = sorted(l for ls in plan.assignments.values() for l in ls)
    assert assigned == list(range(32))
    for name in ("cuda:0", "cuda:1"):
        assert plan.placement.used_bytes[name] <= RTX3050 - 512 * MB, plan.placement.used_bytes
    print(f"  shape plan splits={plan.splits} used_mb="
          f"{ {k: round(v / MB, 1) for k, v in plan.placement.used_bytes.items()} }")


test_6gb_model_fits_dual_gpu_with_cpu_spare()
test_12gb_and_33gb_models_spill_to_cpu_validly()
test_optimality_against_brute_force_and_greedy()
test_cpu_only_and_single_gpu_modes()
test_infeasible_and_invalid_inputs()
test_plan_for_real_model_shape()

print("ATLAS-403 PASS: optimal hybrid splits valid for 6GB/12GB/33GB on 2x6GB GPUs + CPU, KV/scratch reserved")
print("ATLAS403_HYBRID_PLANNER_OK")
