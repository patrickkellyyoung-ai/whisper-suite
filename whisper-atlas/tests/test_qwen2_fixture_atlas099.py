"""ATLAS-099 tests: Qwen2 synthetic golden fixture generator.

Run: python tests/test_qwen2_fixture_atlas099.py   (prints "ATLAS-099 PASS" on success)
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import generate_qwen2_fixture as gen  # noqa: E402
from atlas.sources.arch_normalize import diff_arch_configs, normalize_gguf_arch, normalize_hf_config  # noqa: E402

COMMITTED = gen.DEFAULT_OUT
FILES = ("single_safetensors/model.safetensors", "single_safetensors/config.json", "model_f32.gguf",
         "expected_logits_f32.npy", "reference_outputs.json")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class QwenFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.a = Path(cls._tmp.name) / "a"
        cls.b = Path(cls._tmp.name) / "b"
        cls.ref = gen.generate(cls.a)
        gen.generate(cls.b)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_generated_fixture_verifies_clean(self):
        self.assertEqual(gen.verify(self.a), [])

    def test_generation_is_deterministic(self):
        for rel in FILES:
            self.assertEqual(sha(self.a / rel), sha(self.b / rel), rel)

    def test_committed_fixture_exists_verifies_and_matches_generator(self):
        for rel in FILES:
            self.assertTrue((COMMITTED / rel).is_file(), rel)
        self.assertEqual(gen.verify(COMMITTED), [])
        for rel in FILES:
            self.assertEqual(sha(COMMITTED / rel), sha(self.a / rel), f"committed {rel} is stale")

    def test_tensor_inventory_and_biases(self):
        sd = load_file(str(self.a / "single_safetensors" / "model.safetensors"))
        self.assertEqual(len(sd), 27)
        biases = sorted(k for k in sd if k.endswith(".bias"))
        self.assertEqual(len(biases), 6)
        self.assertTrue(all(".self_attn.o_proj." not in k for k in biases))
        for k in biases:
            self.assertGreater(float(sd[k].abs().max()), 0.05, k)
        self.assertEqual(tuple(sd["model.layers.0.self_attn.q_proj.bias"].shape), (64,))
        self.assertEqual(tuple(sd["model.layers.0.self_attn.k_proj.bias"].shape), (32,))  # GQA: 2 kv heads x 16

    def test_reference_outputs_consistent(self):
        logits = np.load(self.a / "expected_logits_f32.npy")
        self.assertEqual(logits.shape, (1, 5, 256))
        self.assertTrue(np.isfinite(logits).all())
        self.assertEqual(self.ref["logits_shape"], [1, 5, 256])
        self.assertEqual(len(self.ref["expected_greedy_next_8"]), 8)
        self.assertEqual(self.ref["last_token_top5_ids"][0], int(np.argmax(logits[0, -1])))
        on_disk = json.loads((self.a / "reference_outputs.json").read_text())
        self.assertEqual(on_disk, self.ref)

    def test_gguf_metadata_matches_config_via_atlas049_normalizer(self):
        parsed = gen.parse_gguf_file(str(self.a / "model_f32.gguf"))
        shapes = {t.name: t.dims for t in parsed.tensors}
        g = normalize_gguf_arch(parsed.metadata, shapes)
        h = normalize_hf_config(json.loads((self.a / "single_safetensors" / "config.json").read_text()))
        self.assertEqual(g["architecture"], "qwen2")
        self.assertEqual(set(g), set(h))  # eps and bos/eos are stored this time: full key parity
        d = diff_arch_configs(g, h)
        for k, (gv, hv) in d.items():  # GGUF stores floats as f32
            self.assertTrue(isinstance(gv, float) and math.isclose(gv, hv, rel_tol=1e-6), (k, gv, hv))

    def test_verify_catches_zeroed_bias(self):
        bad = Path(self._tmp.name) / "bad_bias"
        shutil.copytree(self.a, bad)
        p = bad / "single_safetensors" / "model.safetensors"
        sd = load_file(str(p))
        sd["model.layers.1.self_attn.v_proj.bias"] = sd["model.layers.1.self_attn.v_proj.bias"] * 0
        save_file(sd, str(p))
        problems = gen.verify(bad)
        self.assertTrue(any("v_proj" in x and "zero" in x for x in problems), problems)

    def test_verify_catches_missing_bias(self):
        bad = Path(self._tmp.name) / "no_bias"
        shutil.copytree(self.a, bad)
        p = bad / "single_safetensors" / "model.safetensors"
        sd = load_file(str(p))
        del sd["model.layers.0.self_attn.q_proj.bias"]
        save_file(sd, str(p))
        problems = gen.verify(bad)
        self.assertTrue(any("missing bias layers.0.q_proj" in x for x in problems), problems)

    def test_verify_catches_tampered_logits(self):
        bad = Path(self._tmp.name) / "bad_logits"
        shutil.copytree(self.a, bad)
        lg = np.load(bad / "expected_logits_f32.npy")
        lg[0, 0, 0] += 0.5
        np.save(bad / "expected_logits_f32.npy", lg)
        problems = gen.verify(bad)
        self.assertTrue(any("logits differ" in x for x in problems), problems)

    def test_verify_catches_tampered_gguf_tensor(self):
        bad = Path(self._tmp.name) / "bad_gguf"
        shutil.copytree(self.a, bad)
        g = bad / "model_f32.gguf"
        raw = bytearray(g.read_bytes())
        raw[-8] ^= 0xFF  # inside the last tensor's data (lm_head)
        g.write_bytes(bytes(raw))
        problems = gen.verify(bad)
        self.assertTrue(any("GGUF tensor" in x for x in problems), problems)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if res.wasSuccessful():
        print(f"ATLAS-099 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
