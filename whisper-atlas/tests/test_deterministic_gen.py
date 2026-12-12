"""ATLAS-160: deterministic generation reproducibility.

Runs the same prompt 5 times with greedy decoding and with seeded temperature sampling
(top-k and top-p) on the real golden fixture, and requires identical token IDs every run.
GPU runs use ``TorchCudaModel`` on the actual CUDA device (tiny model, <1 MB of VRAM); when CUDA is
absent those classes are skipped visibly and only the pure sampler tests run.

Run: python tests/test_deterministic_gen.py   (prints "ATLAS-160 PASS")
"""
from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.sampling.topk import sample_top_k  # noqa: E402
from atlas.sampling.topp import sample_top_p  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
REF = json.loads((GOLDEN / "reference_outputs.json").read_text(encoding="utf-8"))
PROMPT = REF["prompt_ids"]
N_NEW = 8
RUNS = 5
HAS_CUDA = torch.cuda.is_available()


def generate(model, prompt, n, sampler):
    """Autoregressive loop: logits of the last position -> sampler -> append."""
    ids, out = list(prompt), []
    for _ in range(n):
        logits = model.forward(ids)[-1].float().cpu().tolist()
        nxt = sampler(logits)
        out.append(nxt)
        ids.append(nxt)
    return out


def seeded(kind, seed, temperature=0.9):
    rng = random.Random(seed)
    if kind == "top_k":
        return lambda lg: sample_top_k(lg, k=20, temperature=temperature, rng=rng)
    return lambda lg: sample_top_p(lg, p=0.9, temperature=temperature, rng=rng)


def greedy(lg):
    return max(range(len(lg)), key=lambda i: (lg[i], -i))


@unittest.skipUnless(HAS_CUDA, "CUDA not available")
class RealModelDeterminism(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from atlas.backends.torch_cuda_model import TorchCudaModel
        cls.Model = TorchCudaModel
        cls.src = open_tensor_source(GOLDEN / "single_safetensors")
        cls.model = TorchCudaModel.from_source(cls.src, device="cuda:0")

    @classmethod
    def tearDownClass(cls):
        del cls.model
        cls.src.close()
        torch.cuda.empty_cache()

    def test_greedy_five_runs_identical_and_match_reference(self):
        runs = [generate(self.model, PROMPT, N_NEW, greedy) for _ in range(RUNS)]
        self.assertEqual(len(runs), 5)
        for r in runs[1:]:
            self.assertEqual(r, runs[0])
        self.assertEqual(len(runs[0]), N_NEW)
        self.assertEqual(runs[0], REF["expected_greedy_next_8"])  # also equals the CPU reference model

    def test_greedy_matches_model_native_generate_greedy(self):
        self.assertEqual(generate(self.model, PROMPT, N_NEW, greedy), self.model.generate_greedy(PROMPT, N_NEW))

    def test_seeded_top_k_five_runs_identical(self):
        runs = [generate(self.model, PROMPT, N_NEW, seeded("top_k", 1234)) for _ in range(RUNS)]
        for r in runs[1:]:
            self.assertEqual(r, runs[0])

    def test_seeded_top_p_five_runs_identical(self):
        runs = [generate(self.model, PROMPT, N_NEW, seeded("top_p", 99)) for _ in range(RUNS)]
        for r in runs[1:]:
            self.assertEqual(r, runs[0])

    def test_different_seeds_actually_change_the_output(self):
        a = generate(self.model, PROMPT, 16, seeded("top_k", 1, temperature=2.0))
        others = {tuple(generate(self.model, PROMPT, 16, seeded("top_k", s, temperature=2.0))) for s in range(2, 8)}
        self.assertTrue(any(list(o) != a for o in others), "seed has no effect: the determinism test would be vacuous")

    def test_temperature_zero_equals_greedy(self):
        t0 = generate(self.model, PROMPT, N_NEW, lambda lg: sample_top_k(lg, k=20, temperature=0.0, rng=random.Random(5)))
        self.assertEqual(t0, REF["expected_greedy_next_8"])

    def test_fresh_model_instances_reproduce_the_same_tokens(self):
        outs = []
        for _ in range(RUNS):
            with open_tensor_source(GOLDEN / "single_safetensors") as src:
                m = self.Model.from_source(src, device="cuda:0")
                outs.append((generate(m, PROMPT, N_NEW, greedy), generate(m, PROMPT, N_NEW, seeded("top_k", 7))))
                del m
        torch.cuda.empty_cache()
        for o in outs[1:]:
            self.assertEqual(o, outs[0])

    def test_interleaving_other_generations_does_not_perturb_a_seeded_run(self):
        base = generate(self.model, PROMPT, N_NEW, seeded("top_k", 42))
        generate(self.model, [5, 6, 7], 4, seeded("top_k", 43))  # unrelated request in between
        self.assertEqual(generate(self.model, PROMPT, N_NEW, seeded("top_k", 42)), base)


class SamplerDeterminism(unittest.TestCase):
    """Pure-Python: always runs, with or without CUDA."""

    def logits(self):
        r = random.Random(0)
        return [r.uniform(-3, 3) for _ in range(256)]

    def test_five_seeded_streams_identical(self):
        lg = self.logits()
        for kind in ("top_k", "top_p"):
            streams = []
            for _ in range(RUNS):
                s = seeded(kind, 2024)
                streams.append([s(lg) for _ in range(32)])
            self.assertTrue(all(x == streams[0] for x in streams), kind)
            self.assertGreater(len(set(streams[0])), 3, "sampler is stuck")

    def test_unseeded_global_random_state_is_not_used(self):
        lg = self.logits()
        a = [seeded("top_k", 11)(lg) for _ in range(1)]
        random.seed(1); x = seeded("top_k", 11)(lg)
        random.seed(2); y = seeded("top_k", 11)(lg)
        self.assertEqual((x, y), (a[0], a[0]))

    def test_greedy_tie_break_is_lowest_index(self):
        self.assertEqual(greedy([1.0, 3.0, 3.0, 2.0]), 1)
        self.assertEqual(sample_top_k([1.0, 3.0, 3.0, 2.0], k=2, temperature=0.0), 1)


def main() -> int:
    res = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not res.wasSuccessful():
        return 1
    print(f"cuda_available={HAS_CUDA} skipped={len(res.skipped)}")
    print(f"ATLAS-160 PASS ({res.testsRun} tests, {RUNS} runs per mode)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
