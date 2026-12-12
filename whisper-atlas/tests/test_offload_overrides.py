import json
import unittest

from atlas.offload.user_overrides import OffloadOverrides, apply_offload_overrides
from atlas.profiles import ExecutionProfile


class OffloadOverridesTests(unittest.TestCase):
    def test_exact_profile_split_and_cache_round_trip(self):
        profile = ExecutionProfile("hybrid", gpu_layers=12, gpu_split=[50, 50],
                                   gpu_devices=["cuda:0", "cuda:1"], expert_cache_mb=512)
        restored = ExecutionProfile.from_dict(json.loads(json.dumps(profile.to_dict())))
        plan = restored.plan_offload(20, ["cuda:0", "cuda:1"])
        self.assertEqual(plan["layers_per_device"], {"cuda:0": 6, "cuda:1": 6})
        self.assertEqual(plan["layer_devices"], ["cuda:0"] * 6 + ["cuda:1"] * 6 + ["cpu"] * 8)
        self.assertEqual(plan["expert_cache_bytes"], 512 * 1024 * 1024)
        self.assertEqual(plan["gpu_split"], {"cuda:0": 0.5, "cuda:1": 0.5})

    def test_nondivisible_counts_and_zero_weight(self):
        plan = apply_offload_overrides(9, OffloadOverrides(gpu_layers=7, gpu_split=[50, 50]),
                                      ["cuda:0", "cuda:1"])
        self.assertEqual(plan["layers_per_device"], {"cuda:0": 4, "cuda:1": 3})
        self.assertEqual(len(plan["layer_devices"]), 9)
        plan = apply_offload_overrides(8, OffloadOverrides(gpu_layers=8, gpu_split=[0, 1]),
                                      ["cuda:0", "cuda:1"])
        self.assertEqual(plan["layer_devices"], ["cuda:1"] * 8)

    def test_invalid_device_ids_and_no_clamping(self):
        for devices in (["cuda"], ["cpu"], ["cuda:-1"], ["cuda:01"], ["cuda:0", "cuda:0"]):
            with self.assertRaises(ValueError):
                OffloadOverrides(gpu_devices=devices)
        with self.assertRaisesRegex(ValueError, "unavailable"):
            apply_offload_overrides(8, OffloadOverrides(gpu_devices=["cuda:2"]), ["cuda:0", "cuda:1"])
        with self.assertRaises(ValueError):
            apply_offload_overrides(8, OffloadOverrides(gpu_layers=9), ["cuda:0"])
        with self.assertRaises(ValueError):
            apply_offload_overrides(8, OffloadOverrides(gpu_layers=1), [])
        with self.assertRaises(ValueError):
            apply_offload_overrides(8, OffloadOverrides(gpu_split=[1, 1]), ["cuda:0"])

    def test_bad_numbers_rejected_at_profile_creation(self):
        for settings in ({"gpu_layers": -1}, {"gpu_layers": True},
                         {"gpu_split": [float("nan"), 1]}, {"gpu_split": [float("inf")]},
                         {"gpu_split": [0, 0]}, {"gpu_split": [-1, 2]},
                         {"expert_cache_mb": -1}, {"expert_cache_mb": 1.5}):
            with self.assertRaises(ValueError):
                ExecutionProfile("invalid", **settings)

    def test_old_profile_and_cpu_only_behavior_preserved(self):
        profile = ExecutionProfile.from_dict({"name": "old", "device_policy": "cpu"})
        plan = profile.plan_offload(4, [])
        self.assertEqual(plan["layer_devices"], ["cpu"] * 4)
        self.assertEqual(profile.plan_offload(4, ["cuda:0"])["layer_devices"], ["cpu"] * 4)
        self.assertEqual(plan["expert_cache_bytes"], 0)
        self.assertEqual(plan["gpu_split"], {})
        plan = apply_offload_overrides(0, OffloadOverrides(gpu_layers=0), [])
        self.assertEqual(plan["layer_devices"], [])
        with self.assertRaises(ValueError):
            ExecutionProfile("cpu", device_policy="cpu", gpu_layers=2)
        with self.assertRaises(ValueError):
            ExecutionProfile("cuda", device_policy="cuda").plan_offload(4, [])


if __name__ == "__main__":
    unittest.main()
