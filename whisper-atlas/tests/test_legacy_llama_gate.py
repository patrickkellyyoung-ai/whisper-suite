from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PROJECTS = ROOT.parent
if str(PROJECTS) not in sys.path:
    sys.path.insert(0, str(PROJECTS))

from atlas.native.cutover.legacy_llama_gate import LEGACY_FLAG, legacy_decision


class LegacyGateTests(unittest.TestCase):
    def test_requires_exact_single_flag(self):
        self.assertFalse(legacy_decision([]).allowed)
        self.assertFalse(legacy_decision(["--legacy-llama=true"]).allowed)
        self.assertTrue(legacy_decision([LEGACY_FLAG]).allowed)
        self.assertFalse(legacy_decision([LEGACY_FLAG, LEGACY_FLAG]).allowed)

    def test_engine_denies_before_server_probe_without_flag(self):
        import swarm_core.engine as engine
        with patch.object(engine, "check_shared_server", side_effect=AssertionError("legacy probe must be gated")):
            result = engine.ensure_shared_engine(model_name="example.gguf", port=18888)
        self.assertFalse(result["ok"])
        self.assertEqual(result["error"], "legacy_runtime_opt_in_required")
        self.assertEqual(result["required_flag"], LEGACY_FLAG)
        self.assertIsNone(result["port"])

    def test_flag_allows_existing_server_reuse_without_launch(self):
        import swarm_core.engine as engine
        with patch.object(sys, "argv", ["app.py", LEGACY_FLAG]), \
             patch.object(engine, "check_shared_server", return_value=True), \
             patch.object(engine, "find_llama_server_exe", side_effect=AssertionError("must reuse")):
            result = engine.ensure_shared_engine(model_name="example.gguf", port=18888)
        self.assertTrue(result["ok"])
        self.assertTrue(result["reused"])
        self.assertEqual(result["port"], 18888)


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(LegacyGateTests))
    print("ATLAS3-163-R2_OK")
    if not result.wasSuccessful():
        raise SystemExit(1)
