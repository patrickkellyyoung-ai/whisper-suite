from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PROJECTS = ROOT.parent
for path in (str(ROOT), str(PROJECTS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from atlas.native.cutover.swarm_core_cutover import verify_native_backend


class CpuReferenceEngine:
    def elementwise_add(self, a, b):
        import torch
        return a + b

    def rmsnorm(self, x, w):
        import torch
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w


class CpuSelector:
    def select(self, preferred=None, verify=True):
        score = SimpleNamespace(to_dict=lambda: {"backend": "cpu", "available": True, "verified": True})
        return SimpleNamespace(backend="cpu", requested=preferred, engine=CpuReferenceEngine(),
                               evidence=["injected CPU reference selector passed"], scores=[score])


class SwarmCoreCutoverTests(unittest.TestCase):
    def test_real_numerical_operations_are_checked(self):
        report = verify_native_backend(preferred="cpu", selector=CpuSelector())
        self.assertTrue(report["ok"])
        self.assertLessEqual(report["verification"]["add_max_abs_error"], 1e-4)
        self.assertLessEqual(report["verification"]["rmsnorm_max_abs_error"], 1e-4)
        self.assertTrue(report["verification"]["finite"])

    def test_bad_tolerance_is_rejected(self):
        for value in (0, -1, float("inf"), 0.02):
            with self.subTest(value=value), self.assertRaises(ValueError):
                verify_native_backend(selector=CpuSelector(), tolerance=value)

    def test_swarm_core_entrypoint_routes_to_native_verification(self):
        import swarm_core.engine as engine
        report = engine.ensure_native_engine(preferred="cpu")
        self.assertTrue(report["ok"])
        self.assertEqual(report["backend"], "cpu")
        self.assertEqual(report["runtime"], "atlas-pure-silicon")


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SwarmCoreCutoverTests))
    print("ATLAS3-173-R2_OK")
    if not result.wasSuccessful():
        raise SystemExit(1)
