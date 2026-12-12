"""ATLAS-139 tests. Run: python tests/test_placement_report_atlas139.py  (prints "ATLAS-139 PASS")."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.backends.placement_report import build_report, mmap_bytes_from_files  # noqa: E402
from atlas.memory.vram_planner import LLAMA2_7B, LLAMA3_8B, MB, DeviceBudget, plan_layer_split  # noqa: E402

TWO = [DeviceBudget("cuda:0", 8192, 1024), DeviceBudget("cuda:1", 8192, 1024)]
GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"


class Report(unittest.TestCase):
    def test_per_layer_device_assignment_matches_plan(self):
        plan = plan_layer_split(LLAMA2_7B, "F16", TWO, ctx_len=512)
        rep = build_report(plan)
        layer_rows = [r for r in rep.layers if r["name"].startswith("L")]
        self.assertEqual([r["device"] for r in layer_rows], plan.layer_device)
        self.assertEqual(len(rep.layers), 32 + 2)
        self.assertEqual((rep.layers[0]["name"], rep.layers[-1]["name"]), ("embed", "head"))
        self.assertEqual(rep.layers[0]["device"], plan.embed_device)

    def test_resident_and_kv_accounting_matches_planner_bytes(self):
        plan = plan_layer_split(LLAMA2_7B, "F16", TWO, ctx_len=512)
        rep = build_report(plan)
        for name, d in rep.devices.items():
            self.assertAlmostEqual(d["resident_mb"], plan.used_bytes[name] / MB, delta=0.011)
            self.assertAlmostEqual(d["resident_mb"], d["weights_mb"] + d["kv_mb"], delta=0.011)
            self.assertAlmostEqual(d["headroom_mb"], d["budget_mb"] - d["resident_mb"], delta=0.011)
            self.assertGreaterEqual(d["headroom_mb"], 0)
        self.assertAlmostEqual(rep.cpu["resident_mb"], plan.used_bytes["cpu"] / MB, delta=0.011)
        self.assertEqual(sum(d["layers"] for d in rep.devices.values()) + rep.cpu["layers"], 32)
        self.assertAlmostEqual(rep.total_kv_mb, 32 * plan.kv_bytes_layer / MB, delta=0.05)

    def test_virtual_mmap_is_separate_from_physical_vram(self):
        plan = plan_layer_split(LLAMA3_8B, "F32", TWO, ctx_len=1024)  # spills: CPU holds a share
        mmap = 32 * 1024 * MB  # a 32 GB mapped file
        rep = build_report(plan, mmap_bytes=mmap)
        self.assertEqual(rep.virtual_mmap_mb, 32 * 1024)
        self.assertNotEqual(rep.virtual_mmap_mb, rep.physical_vram_mb)
        self.assertLess(rep.physical_vram_mb, sum(d["budget_mb"] for d in rep.devices.values()) + 0.1)
        self.assertGreater(rep.cpu["resident_mb"], 0)
        # physical VRAM is exactly the sum of per-GPU resident MB and excludes CPU bytes and the mmap
        self.assertAlmostEqual(rep.physical_vram_mb, sum(d["resident_mb"] for d in rep.devices.values()), delta=0.011)
        self.assertTrue(any("not VRAM" in n for n in rep.notes))
        # changing only the mmap size never changes physical VRAM
        self.assertEqual(build_report(plan, mmap_bytes=1).physical_vram_mb, rep.physical_vram_mb)

    def test_real_file_sizes_for_mmap(self):
        files = [GOLDEN / "model_f32.gguf", GOLDEN / "model_q8_0.gguf"]
        total = mmap_bytes_from_files(files)
        self.assertEqual(total, sum(f.stat().st_size for f in files))
        self.assertGreater(total, 100_000)
        rep = build_report(plan_layer_split(LLAMA2_7B, "F16", TWO, ctx_len=512), mmap_bytes=total)
        self.assertAlmostEqual(rep.virtual_mmap_mb, total / MB, delta=0.011)
        with self.assertRaises(FileNotFoundError):
            mmap_bytes_from_files([GOLDEN / "nope.gguf"])

    def test_measured_vram_compared_to_plan(self):
        plan = plan_layer_split(LLAMA2_7B, "F16", TWO, ctx_len=512)
        planned0 = plan.used_bytes["cuda:0"]
        rep = build_report(plan, measured_vram_bytes={"cuda:0": planned0 + 5 * MB})
        text = rep.render_text()
        self.assertIn("measured cuda:0", text)
        self.assertIn("+5.0", text)
        with self.assertRaises(ValueError):
            build_report(plan, measured_vram_bytes={"cuda:9": 1})
        with self.assertRaises(ValueError):
            build_report(plan, mmap_bytes=-1)

    def test_no_gpu_everything_is_cpu_and_zero_vram(self):
        rep = build_report(plan_layer_split(LLAMA2_7B, "Q4_0", [], ctx_len=256), mmap_bytes=3 * 1024 * MB)
        self.assertEqual(rep.devices, {})
        self.assertEqual(rep.physical_vram_mb, 0)
        self.assertEqual(rep.virtual_mmap_mb, 3072)
        self.assertEqual(rep.cpu["layers"], 32)

    def test_json_and_text_render(self):
        rep = build_report(plan_layer_split(LLAMA2_7B, "F16", TWO, ctx_len=512), mmap_bytes=13 * 1024 * MB)
        d = json.loads(rep.to_json())
        self.assertEqual(d["virtual_mmap_mb"], 13 * 1024)
        self.assertIn("physical_vram_mb", d)
        text = rep.render_text()
        for needle in ("physical VRAM", "virtual mmap", "cuda:0", "cuda:1", "L31", "embed", "head"):
            self.assertIn(needle, text)

    def test_hybrid_plan_report_lists_cpu_layers(self):
        plan = plan_layer_split(LLAMA3_8B, "F32", TWO, ctx_len=1024)
        rep = build_report(plan)
        cpu_rows = [r for r in rep.layers if r["device"] == "cpu" and r["name"].startswith("L")]
        self.assertEqual(len(cpu_rows), rep.cpu["layers"])
        self.assertGreaterEqual(len(cpu_rows), 1)
        self.assertTrue(all(r["kv_mb"] > 0 for r in cpu_rows))


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful():
        print(f"ATLAS-139 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
