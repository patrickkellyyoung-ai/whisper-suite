"""ATLAS-049 tests: GGUF architecture key normalizer.

Run: python tests/test_gguf_arch_atlas049.py   (prints "ATLAS-049 PASS" on success)
"""
from __future__ import annotations

import json
import struct
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.errors import InvalidModelError, UnsupportedArchError  # noqa: E402
from atlas.sources.gguf_source import (  # noqa: E402
    ARCH_CONFIG_KEYS,
    diff_arch_configs,
    normalize_gguf_arch,
    normalize_hf_config,
    shared_keys,
)

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_gguf(path: Path):
    """Minimal real GGUF v3 reader: returns (metadata dict, {tensor name: dims})."""
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def rstr():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                return [rval(et) for _ in range(n)]
            fmt = _SCALARS[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        meta = {}
        for _ in range(n_kv):
            k = rstr()
            (t,) = struct.unpack("<I", f.read(4))
            meta[k] = rval(t)
        shapes = {}
        for _ in range(n_tensors):
            name = rstr()
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            f.read(4 + 8)  # dtype + offset
            shapes[name] = dims
        return meta, shapes


def qwen_meta(**over):
    m = {
        "general.architecture": "qwen2",
        "qwen2.block_count": 24,
        "qwen2.embedding_length": 896,
        "qwen2.attention.head_count": 14,
        "qwen2.attention.head_count_kv": 2,
        "qwen2.feed_forward_length": 4864,
        "qwen2.context_length": 32768,
        "qwen2.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen2.rope.freq_base": 1000000.0,
        "tokenizer.ggml.bos_token_id": 151643,
        "tokenizer.ggml.eos_token_id": 151645,
    }
    m.update(over)
    return m


class GoldenParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.shapes = read_gguf(GOLDEN / "model_f32.gguf")
        cls.q8_meta, cls.q8_shapes = read_gguf(GOLDEN / "model_q8_0.gguf")
        cls.cfg = json.loads((GOLDEN / "single_safetensors" / "config.json").read_text())

    def test_golden_gguf_matches_config_json(self):
        g = normalize_gguf_arch(self.meta, self.shapes)
        h = normalize_hf_config(self.cfg)
        self.assertEqual(diff_arch_configs(g, h), {})
        for k in ("architecture", "vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads",
                  "num_key_value_heads", "intermediate_size", "max_position_embeddings", "rope_theta"):
            self.assertIn(k, shared_keys(g, h), k)
        self.assertEqual(g["vocab_size"], 256)
        self.assertEqual(g["num_key_value_heads"], 2)

    def test_q8_0_file_gives_same_config(self):
        self.assertEqual(normalize_gguf_arch(self.q8_meta, self.q8_shapes),
                         normalize_gguf_arch(self.meta, self.shapes))

    def test_absent_keys_are_not_invented(self):
        g = normalize_gguf_arch(self.meta, self.shapes)
        self.assertNotIn("rms_norm_eps", g)  # golden file does not store it
        self.assertNotIn("bos_token_id", g)

    def test_tampered_value_is_detected(self):
        bad = dict(self.meta)
        bad["llama.block_count"] = 3
        d = diff_arch_configs(normalize_gguf_arch(bad, self.shapes), normalize_hf_config(self.cfg))
        self.assertEqual(d, {"num_hidden_layers": (3, 2)})

    def test_output_keys_are_canonical_and_ordered(self):
        g = normalize_gguf_arch(self.meta, self.shapes)
        self.assertEqual(list(g), [k for k in ARCH_CONFIG_KEYS if k in g])


class Synthetic(unittest.TestCase):
    def test_qwen2_full(self):
        g = normalize_gguf_arch(qwen_meta())
        self.assertEqual(g["architecture"], "qwen2")
        self.assertEqual(g["num_key_value_heads"], 2)
        self.assertEqual(g["rope_theta"], 1000000.0)
        self.assertEqual(g["rms_norm_eps"], 1e-6)
        self.assertEqual((g["bos_token_id"], g["eos_token_id"]), (151643, 151645))

    def test_qwen2_matches_equivalent_hf_config(self):
        hf = {"model_type": "qwen2", "hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14,
              "num_key_value_heads": 2, "intermediate_size": 4864, "max_position_embeddings": 32768,
              "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "bos_token_id": 151643, "eos_token_id": 151645}
        self.assertEqual(diff_arch_configs(normalize_gguf_arch(qwen_meta()), normalize_hf_config(hf)), {})

    def test_gqa_default_when_kv_heads_absent(self):
        m = qwen_meta()
        del m["qwen2.attention.head_count_kv"]
        self.assertEqual(normalize_gguf_arch(m)["num_key_value_heads"], 14)

    def test_vocab_from_tokenizer_tokens(self):
        g = normalize_gguf_arch(qwen_meta(**{"tokenizer.ggml.tokens": ["a", "b", "c"]}))
        self.assertEqual(g["vocab_size"], 3)

    def test_vocab_from_tensor_shape_either_orientation(self):
        for shape in ((896, 1000), (1000, 896)):
            g = normalize_gguf_arch(qwen_meta(), {"token_embd.weight": shape})
            self.assertEqual(g["vocab_size"], 1000)

    def test_vocab_from_hf_style_embedding_name(self):
        g = normalize_gguf_arch(qwen_meta(), {"model.embed_tokens.weight": (1000, 896)})
        self.assertEqual(g["vocab_size"], 1000)

    def test_architecture_name_case_insensitive(self):
        self.assertEqual(normalize_gguf_arch(qwen_meta(**{"general.architecture": "Qwen2"}))["architecture"], "qwen2")

    def test_unsupported_architecture_raises(self):
        for arch in ("mamba", "", None):
            with self.assertRaises(UnsupportedArchError):
                normalize_gguf_arch({"general.architecture": arch})
        with self.assertRaises(UnsupportedArchError):
            normalize_gguf_arch({})
        with self.assertRaises(UnsupportedArchError):
            normalize_hf_config({"model_type": "gpt2"})

    def test_missing_required_key_names_the_key(self):
        m = qwen_meta()
        del m["qwen2.block_count"]
        with self.assertRaises(InvalidModelError) as cm:
            normalize_gguf_arch(m)
        self.assertIn("qwen2.block_count", str(cm.exception.cause))

    def test_bad_tensor_rank_rejected(self):
        with self.assertRaises(InvalidModelError):
            normalize_gguf_arch(qwen_meta(), {"token_embd.weight": (1, 2, 3)})

    def test_other_arch_prefix_keys_ignored(self):
        m = qwen_meta(**{"llama.block_count": 99})
        self.assertEqual(normalize_gguf_arch(m)["num_hidden_layers"], 24)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if res.wasSuccessful():
        print(f"ATLAS-049 PASS ({res.testsRun} tests)")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
