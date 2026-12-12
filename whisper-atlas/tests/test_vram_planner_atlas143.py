"""ATLAS-143 tests. Run: python tests/test_vram_planner_atlas143.py  (prints "ATLAS-143 PASS")."""
from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.errors import OutOfMemoryError  # noqa: E402
from atlas.memory.vram_planner import (LLAMA2_7B, LLAMA3_8B, MB, QWEN2_7B, DeviceBudget, ModelShape,  # noqa: E402
                                       PlannerInputError, estimate_model_mb, kv_bytes_per_layer, plan_layer_split)

TWO_8GB = [DeviceBudget("cuda:0", 8192, 1024), DeviceBudget("cuda:1", 8192, 1024)]


def check_invariants(tc: unittest.TestCase, plan, gpus):
    sh = plan.shape
    tc.assertEqual(len(plan.layer_device), sh.num_layers)
    for g in gpus:  # never exceeds the budget
        tc.assertLessEqual(plan.used_bytes[g.name], g.usable_bytes, g.name)
    order = [g.name for g in gpus] + ["cpu"]
    ranks = [order.index(d) for d in plan.layer_device]
    tc.assertEqual(ranks, sorted(ranks), "layers must be GPU0 block, GPU1 block, CPU tail")
    emb = plan.embed_device  # embedding / head accounting
    tc.assertIn(emb, order); tc.assertIn(plan.head_device, order)
    from atlas.memory.vram_planner import _w_bytes
    total = (sh.num_layers * (plan.layer_bytes + plan.kv_bytes_layer) + _w_bytes(sh.embed_params(), plan.dtype)
             + _w_bytes(sh.head_params(), plan.dtype))
    tc.assertEqual(sum(plan.used_bytes.values()), total, "every byte is placed exactly once")


class Planner(unittest.TestCase):
    def test_known_parameter_counts(self):
        self.assertEqual(LLAMA2_7B.layer_params(), 202_383_360)
        self.assertEqual(LLAMA2_7B.total_params(), 6_738_415_616)
        self.assertEqual(LLAMA3_8B.total_params(), 8_030_261_248)
        self.assertEqual(QWEN2_7B.layer_params() - ModelShape(28, 3584, 18944, 28, 4, 152064).layer_params(),
                         3584 + 2 * 4 * 128)  # QKV biases
        self.assertAlmostEqual(estimate_model_mb(LLAMA2_7B, "F16"), 6_738_415_616 * 2 / MB, places=3)
        self.assertLess(estimate_model_mb(LLAMA2_7B, "Q4_0"), estimate_model_mb(LLAMA2_7B, "Q8_0"))

    def test_kv_bytes(self):
        self.assertEqual(kv_bytes_per_layer(LLAMA2_7B, 2048), 2 * 2048 * 32 * 128 * 2)
        self.assertEqual(kv_bytes_per_layer(LLAMA3_8B, 2048), 2 * 2048 * 8 * 128 * 2)  # GQA is 4x smaller
        self.assertEqual(kv_bytes_per_layer(LLAMA2_7B, 0), 0)

    def test_acceptance_32_layer_model_on_two_8gb_cards(self):
        plan = plan_layer_split(LLAMA2_7B, "F16", TWO_8GB, ctx_len=512)
        check_invariants(self, plan, TWO_8GB)
        self.assertTrue(plan.fits_fully_on_gpu)
        self.assertEqual(plan.embed_device, "cuda:0")
        self.assertEqual(plan.head_device, "cuda:1")
        r = plan.ranges()
        self.assertEqual(r["cuda:0"][0], 0)
        self.assertEqual(r["cuda:1"][1], 31)
        self.assertEqual(r["cuda:0"][1] + 1, r["cuda:1"][0])  # contiguous hand-off
        self.assertEqual(len(plan.layers_on("cuda:0")) + len(plan.layers_on("cuda:1")), 32)
        self.assertEqual(plan.warnings, [])

    def test_8b_f16_layers_first_embed_and_head_spill_to_cpu(self):
        plan = plan_layer_split(LLAMA3_8B, "F16", TWO_8GB, ctx_len=2048)
        check_invariants(self, plan, TWO_8GB)
        self.assertFalse(plan.fits_fully_on_gpu)
        self.assertEqual(plan.gpu_layer_count, 32)  # layers take priority over embedding/head
        self.assertEqual((plan.embed_device, plan.head_device), ("cpu", "cpu"))
        self.assertTrue(any("LM head runs on CPU" in w for w in plan.warnings))

    def test_8b_f32_spills_tail_layers_to_cpu(self):
        plan = plan_layer_split(LLAMA3_8B, "F32", TWO_8GB, ctx_len=2048)
        check_invariants(self, plan, TWO_8GB)
        self.assertFalse(plan.fits_fully_on_gpu)
        cpu = plan.layers_on("cpu")
        self.assertGreaterEqual(len(cpu), 1)
        self.assertEqual(cpu, list(range(32 - len(cpu), 32)))
        self.assertGreater(plan.used_bytes["cpu"], 0)

    def test_q8_makes_the_same_8b_model_fit(self):
        plan = plan_layer_split(LLAMA3_8B, "Q8_0", TWO_8GB, ctx_len=2048)
        check_invariants(self, plan, TWO_8GB)
        self.assertTrue(plan.fits_fully_on_gpu)

    def test_big_first_gpu_takes_everything(self):
        gpus = [DeviceBudget("cuda:0", 24000, 500), DeviceBudget("cuda:1", 8192, 1024)]
        plan = plan_layer_split(LLAMA2_7B, "Q8_0", gpus, ctx_len=512)
        check_invariants(self, plan, gpus)
        self.assertEqual(set(plan.layer_device), {"cuda:0"})
        self.assertEqual((plan.embed_device, plan.head_device), ("cuda:0", "cuda:0"))
        self.assertEqual(plan.used_bytes["cuda:1"], 0)

    def test_no_gpu_and_reserve_swallowing_vram(self):
        plan = plan_layer_split(LLAMA2_7B, "Q4_0", [], ctx_len=256)
        self.assertEqual(set(plan.layer_device), {"cpu"})
        self.assertEqual((plan.embed_device, plan.head_device), ("cpu", "cpu"))
        starved = [DeviceBudget("cuda:0", 1000, 1500)]  # reserve > free -> zero budget
        plan2 = plan_layer_split(LLAMA2_7B, "Q4_0", starved, ctx_len=256)
        self.assertEqual(plan2.gpu_layer_count, 0)
        self.assertEqual(plan2.used_bytes["cuda:0"], 0)

    def test_reserve_is_honoured(self):
        a = plan_layer_split(LLAMA3_8B, "F16", [DeviceBudget("g", 8192, 0)], ctx_len=512)
        b = plan_layer_split(LLAMA3_8B, "F16", [DeviceBudget("g", 8192, 2048)], ctx_len=512)
        self.assertGreater(a.gpu_layer_count, b.gpu_layer_count)
        self.assertLessEqual(b.used_bytes["g"], 6144 * MB)

    def test_cpu_ram_limit_raises_oom(self):
        with self.assertRaises(OutOfMemoryError):
            plan_layer_split(LLAMA3_8B, "F16", [], ctx_len=512, cpu_ram_mb=4096)
        plan_layer_split(LLAMA3_8B, "F16", [], ctx_len=512, cpu_ram_mb=64 * 1024)  # ample RAM is fine

    def test_more_vram_never_means_fewer_gpu_layers(self):
        prev = -1
        for free in range(1000, 20001, 500):
            p = plan_layer_split(LLAMA3_8B, "F16", [DeviceBudget("g0", free, 512), DeviceBudget("g1", 6000, 512)], ctx_len=1024)
            self.assertGreaterEqual(p.gpu_layer_count, prev, free)
            prev = p.gpu_layer_count

    def test_property_random_models_and_budgets(self):
        rng = random.Random(143)
        for _ in range(300):
            heads = rng.choice([8, 16, 32])
            kvh = rng.choice([h for h in (1, 2, 4, 8, 16, 32) if h <= heads and heads % h == 0])
            sh = ModelShape(rng.randint(1, 80), heads * rng.choice([32, 64, 128]), rng.choice([512, 2048, 11008]),
                            heads, kvh, rng.choice([1000, 32000, 128000]), tie_embeddings=rng.random() < .3,
                            attn_bias=rng.random() < .3)
            gpus = [DeviceBudget(f"cuda:{i}", rng.uniform(0, 12000), rng.uniform(0, 2000)) for i in range(rng.randint(0, 3))]
            plan = plan_layer_split(sh, rng.choice(["F16", "Q8_0", "Q4_0", "F32"]), gpus, ctx_len=rng.choice([0, 512, 4096]),
                                    batch=rng.randint(1, 4))
            check_invariants(self, plan, gpus)

    def test_input_validation(self):
        with self.assertRaises(PlannerInputError):
            plan_layer_split(LLAMA2_7B, "F8", TWO_8GB)
        with self.assertRaises(PlannerInputError):
            plan_layer_split(LLAMA2_7B, "F16", [DeviceBudget("a", 1), DeviceBudget("a", 1)])
        with self.assertRaises(PlannerInputError):
            plan_layer_split(LLAMA2_7B, "F16", [DeviceBudget("cpu", 1)])
        with self.assertRaises(PlannerInputError):
            ModelShape(0, 64, 128, 4, 2, 100)
        with self.assertRaises(PlannerInputError):
            ModelShape(2, 64, 128, 4, 3, 100)
        with self.assertRaises(PlannerInputError):
            kv_bytes_per_layer(LLAMA2_7B, -1)

    def test_to_dict_is_json_serialisable(self):
        import json
        d = plan_layer_split(LLAMA2_7B, "F16", TWO_8GB, ctx_len=512).to_dict()
        self.assertEqual(json.loads(json.dumps(d))["layers"], 32)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if res.wasSuccessful():
        print(f"ATLAS-143 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
