import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.profiles import ExecutionProfile

SCRIPT = ROOT / "dashboard" / "js" / "phase2_offload.js"


class DashboardPhase2OffloadTests(unittest.TestCase):
    def _request(self, **changes):
        state = {"totalLayers": 32, "gpu0Layers": 10, "gpu1Layers": 6, "expertCacheMb": 256,
                 "maxExpertCacheMb": 1024, "availableDevices": ["cuda:0", "cuda:1"]}
        state.update(changes)
        return subprocess.run(["node", str(SCRIPT), "--json", json.dumps(state)],
                              capture_output=True, text=True, timeout=20)

    def test_generated_profile_drives_exact_backend_layer_placement(self):
        result = self._request()
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        profile = ExecutionProfile.from_dict(data["profile"])
        plan = profile.plan_offload(32, ["cuda:0", "cuda:1"])
        self.assertEqual(plan["layer_devices"], ["cuda:0"] * 10 + ["cuda:1"] * 6 + ["cpu"] * 16)
        self.assertEqual(plan["expert_cache_bytes"], 256 * 1024 * 1024)
        self.assertEqual(data["expertCacheBytes"], plan["expert_cache_bytes"])
        self.assertEqual(data["preview"]["cpuLayers"], 16)
        print("dashboard payload -> real ExecutionProfile:", plan["layers_per_device"],
              "CPU:", plan["cpu_layers"], "expert cache bytes:", plan["expert_cache_bytes"])

    def test_cpu_only_and_gpu1_only_are_valid_without_phantom_gpu0(self):
        for gpu0, gpu1, available in ((0, 0, []), (0, 7, ["cuda:1"]), (7, 0, ["cuda:0"])):
            with self.subTest(gpu0=gpu0, gpu1=gpu1):
                result = self._request(gpu0Layers=gpu0, gpu1Layers=gpu1, availableDevices=available)
                self.assertEqual(result.returncode, 0, result.stderr)
                profile = ExecutionProfile.from_dict(json.loads(result.stdout)["profile"])
                plan = profile.plan_offload(32, available)
                self.assertEqual(plan["layer_devices"].count("cuda:0"), gpu0)
                self.assertEqual(plan["layer_devices"].count("cuda:1"), gpu1)
                self.assertEqual(plan["cpu_layers"], 32 - gpu0 - gpu1)

    def test_zero_budget_and_all_gpu_preserve_exact_user_settings(self):
        result = self._request(gpu0Layers=13, gpu1Layers=19, expertCacheMb=0)
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        plan = ExecutionProfile.from_dict(data["profile"]).plan_offload(32, ["cuda:0", "cuda:1"])
        self.assertEqual(plan["layers_per_device"], {"cuda:0": 13, "cuda:1": 19})
        self.assertEqual(plan["cpu_layers"], 0)
        self.assertEqual(plan["expert_cache_bytes"], 0)
        self.assertIn("validate live memory", data["preview"]["scope"])

    def test_invalid_requests_fail_without_clamping_or_success_payload(self):
        for changes in ({"gpu0Layers": 27}, {"gpu1Layers": -1}, {"gpu0Layers": 1.5},
                        {"gpu0Layers": True}, {"expertCacheMb": 1025},
                        {"expertCacheMb": -1}, {"availableDevices": ["cuda:0"]},
                        {"availableDevices": ["cuda:0", "cuda:0"]},
                        {"availableDevices": ["cuda"]}, {"name": ""}):
            with self.subTest(changes=changes):
                result = self._request(**changes)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("Error:", result.stderr)


def main() -> int:
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(DashboardPhase2OffloadTests))
    if not result.wasSuccessful():
        return 1
    print("ATLAS-426 PASS: real dashboard payloads drive exact backend GPU/CPU splits and expert cache budgets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
