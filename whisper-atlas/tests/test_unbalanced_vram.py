"""ATLAS-222: asymmetric free-VRAM placement without large GPU allocations."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.memory.placement import Device, LayerCost, plan_placement
from atlas.memory.topology import probe_topology
from atlas.memory.vram_planner import (
    LLAMA2_7B, MB, DeviceBudget, plan_layer_split,
)

GIB = 1024 * MB


class UnbalancedVRAMTests(unittest.TestCase):
    def test_two_gib_busy_seven_gib_idle(self):
        budgets = [
            DeviceBudget("cuda:0", 2 * 1024, 512),
            DeviceBudget("cuda:1", 7 * 1024, 512),
        ]
        plan = plan_layer_split(LLAMA2_7B, "Q8_0", budgets, ctx_len=512)
        self.assertGreater(len(plan.layers_on("cuda:1")), len(plan.layers_on("cuda:0")))
        self.assertEqual(plan.gpu_layer_count, 32)
        for budget in budgets:
            self.assertLessEqual(plan.used_bytes[budget.name], budget.usable_bytes)
        print("2GiB/7GiB layers:", {b.name: len(plan.layers_on(b.name)) for b in budgets})

    def test_replanning_changes_with_free_vram(self):
        layers = [LayerCost(i, 256 * MB, 16 * MB) for i in range(24)]

        def plan(free0, free1):
            return plan_placement(
                layers,
                [Device("cuda:0", free0, 512 * MB),
                 Device("cuda:1", free1, 512 * MB), Device("cpu", 16 * GIB)],
            )

        first = plan(2 * GIB, 7 * GIB)
        second = plan(7 * GIB, 2 * GIB)
        self.assertGreater(len(first.layers_on("cuda:1")), len(first.layers_on("cuda:0")))
        self.assertGreater(len(second.layers_on("cuda:0")), len(second.layers_on("cuda:1")))
        self.assertNotEqual(first.assignments, second.assignments)
        self.assertEqual(first.layers_on("cpu"), [])
        self.assertEqual(second.layers_on("cpu"), [])
        self.assertTrue(first.valid())
        self.assertTrue(second.valid())
        self.assertEqual(sum(first.used_bytes.values()), sum(c.total_bytes for c in layers))

    def test_starved_gpu_spills_without_exceeding_reserve(self):
        layers = [LayerCost(i, 256 * MB) for i in range(12)]
        plan = plan_placement(
            layers,
            [Device("cuda:0", 512 * MB, 512 * MB),
             Device("cuda:1", 2 * GIB, 512 * MB), Device("cpu", 8 * GIB)],
        )
        self.assertEqual(plan.layers_on("cuda:0"), [])
        self.assertEqual(len(plan.layers_on("cuda:1")), 6)
        self.assertEqual(len(plan.layers_on("cpu")), 6)
        self.assertTrue(plan.valid())

    def test_live_free_vram_is_used_as_capacity(self):
        topology = probe_topology()
        if not topology.cuda_available:
            self.skipTest("real CUDA required for live capacity probe")
        devices = [
            Device(f"cuda:{d.index}", d.free_vram_bytes, d.reserve_margin_bytes)
            for d in topology.devices
        ]
        devices.append(Device("cpu", 64 * MB))
        plan = plan_placement([LayerCost(i, MB) for i in range(8)], devices)
        for gpu in topology.devices:
            name = f"cuda:{gpu.index}"
            self.assertEqual(plan.devices[name].usable_bytes, gpu.usable_vram_bytes)
            self.assertLessEqual(plan.used_bytes[name], gpu.usable_vram_bytes)
        self.assertTrue(plan.valid())


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(UnbalancedVRAMTests)
    )
    if not result.wasSuccessful() or result.skipped:
        return 1
    print("ATLAS-222 PASS: asymmetric, changing and live VRAM capacities honored")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
