"""Tests for atlas/native/gguf/name_canonicalizer.py (ATLAS3-038-R2).

Run: python atlas\\native\\gguf\\test_name_canonicalizer.py
Prints: ATLAS3-038-R2_OK
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import name_canonicalizer as nc  # noqa: E402


class LlamaHFTests(unittest.TestCase):
    def test_llama_attention_projections(self):
        expected = {
            "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k",
            "self_attn.v_proj": "attn_v",
            "self_attn.o_proj": "attn_output",
        }
        for src, role in expected.items():
            self.assertEqual(
                nc.canonicalize_name(f"model.layers.5.{src}.weight"),
                f"blk.5.{role}.weight",
            )

    def test_llama_mlp_projections(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.7.mlp.gate_proj.weight"),
            "blk.7.ffn_gate.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.7.mlp.up_proj.weight"),
            "blk.7.ffn_up.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.7.mlp.down_proj.weight"),
            "blk.7.ffn_down.weight")

    def test_llama_norms(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.input_layernorm.weight"),
            "blk.0.attn_norm.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.post_attention_layernorm.weight"),
            "blk.0.ffn_norm.weight")

    def test_global_tensors(self):
        self.assertEqual(nc.canonicalize_name("model.embed_tokens.weight"), "token_embd.weight")
        self.assertEqual(nc.canonicalize_name("model.norm.weight"), "output_norm.weight")
        self.assertEqual(nc.canonicalize_name("lm_head.weight"), "output.weight")

    def test_rotary_embeddings_map_to_rope_freqs(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.self_attn.rotary_emb.inv_freq"),
            "blk.0.rope_freqs.weight")

    def test_transformer_prefix_is_accepted(self):
        self.assertEqual(
            nc.canonicalize_name("transformer.layers.2.mlp.up_proj.weight"),
            "blk.2.ffn_up.weight")

    def test_layer_prefix_without_model_prefix(self):
        self.assertEqual(
            nc.canonicalize_name("layers.11.self_attn.v_proj.weight"),
            "blk.11.attn_v.weight")

    def test_bias_suffix_is_preserved(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.self_attn.q_proj.bias"),
            "blk.0.attn_q.bias")


class QwenFamilyTests(unittest.TestCase):
    def test_qwen2_qkv_projections(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.1.self_attn.q_proj.weight"),
            "blk.1.attn_q.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.1.self_attn.k_proj.bias"),
            "blk.1.attn_k.bias")

    def test_qwen3_qk_norm_tensors(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.2.self_attn.q_norm.weight"),
            "blk.2.attn_q_norm.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.2.self_attn.k_norm.weight"),
            "blk.2.attn_k_norm.weight")

    def test_qwen_moe_router_and_shared_expert(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.gate.weight"),
            "blk.4.ffn_gate_inp.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.shared_expert.gate_proj.weight"),
            "blk.4.ffn_gate_shexp.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.shared_expert.up_proj.weight"),
            "blk.4.ffn_up_shexp.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.shared_expert.down_proj.weight"),
            "blk.4.ffn_down_shexp.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.shared_expert_gate.weight"),
            "blk.4.ffn_gate_inp_shexp.weight")

    def test_qwen_moe_per_expert_tensors_keep_expert_index(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.experts.7.gate_proj.weight"),
            "blk.4.ffn_gate_exps.expert7.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.experts.0.up_proj.weight"),
            "blk.4.ffn_up_exps.expert0.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.4.mlp.experts.3.down_proj.weight"),
            "blk.4.ffn_down_exps.expert3.weight")


class GemmaFamilyTests(unittest.TestCase):
    def test_gemma_standard_layers(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.self_attn.o_proj.weight"),
            "blk.0.attn_output.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.0.input_layernorm.weight"),
            "blk.0.attn_norm.weight")

    def test_gemma2_extra_norms(self):
        self.assertEqual(
            nc.canonicalize_name("model.layers.9.pre_feedforward_layernorm.weight"),
            "blk.9.post_attention_norm.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.9.post_feedforward_layernorm.weight"),
            "blk.9.post_ffw_norm.weight")
        self.assertEqual(
            nc.canonicalize_name("model.layers.9.post_attention_layernorm.weight"),
            "blk.9.ffn_norm.weight")

    def test_gemma_globals(self):
        self.assertEqual(nc.canonicalize_name("model.embed_tokens.weight"), "token_embd.weight")
        self.assertEqual(nc.canonicalize_name("model.norm.weight"), "output_norm.weight")


class IdempotenceTests(unittest.TestCase):
    def test_canonical_gguf_names_pass_through(self):
        names = [
            "blk.0.attn_q.weight",
            "blk.31.ffn_down.weight",
            "blk.2.attn_k.bias",
            "token_embd.weight",
            "output.weight",
            "output_norm.weight",
            "blk.0.ffn_gate_exps.expert5.weight",
        ]
        for name in names:
            self.assertTrue(nc.is_canonical(name), name)
            self.assertEqual(nc.canonicalize_name(name), name)

    def test_double_canonicalization_is_stable(self):
        once = nc.canonicalize_name("model.layers.6.mlp.gate_proj.weight")
        self.assertEqual(nc.canonicalize_name(once), once)


class StateDictTests(unittest.TestCase):
    def test_full_tiny_state_dict_roundtrip(self):
        state = {
            "model.embed_tokens.weight": "emb",
            "model.layers.0.input_layernorm.weight": "in0",
            "model.layers.0.self_attn.q_proj.weight": "q0",
            "model.layers.0.self_attn.k_proj.weight": "k0",
            "model.layers.0.self_attn.v_proj.weight": "v0",
            "model.layers.0.self_attn.o_proj.weight": "o0",
            "model.layers.0.post_attention_layernorm.weight": "post0",
            "model.layers.0.mlp.gate_proj.weight": "g0",
            "model.layers.0.mlp.up_proj.weight": "u0",
            "model.layers.0.mlp.down_proj.weight": "d0",
            "model.norm.weight": "norm",
            "lm_head.weight": "head",
        }
        out = nc.canonicalize_state_dict(state)
        self.assertEqual(out["token_embd.weight"], "emb")
        self.assertEqual(out["blk.0.attn_q.weight"], "q0")
        self.assertEqual(out["blk.0.ffn_down.weight"], "d0")
        self.assertEqual(out["output_norm.weight"], "norm")
        self.assertEqual(out["output.weight"], "head")
        self.assertEqual(len(out), len(state))

    def test_collision_between_two_sources_raises(self):
        with self.assertRaises(nc.CanonicalizationConflict):
            nc.canonicalize_state_dict({
                "model.layers.0.self_attn.q_proj.weight": 1,
                "blk.0.attn_q.weight": 2,
            })

    def test_duplicate_source_names_are_fine(self):
        mapping = nc.canonicalize_names(
            ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.q_proj.weight"])
        self.assertEqual(mapping["model.layers.0.self_attn.q_proj.weight"], "blk.0.attn_q.weight")

    def test_non_strict_keeps_unknown_names(self):
        out = nc.canonicalize_names(
            ["model.layers.0.self_attn.q_proj.weight", "custom.thing.weight"], strict=False)
        self.assertEqual(out["custom.thing.weight"], "custom.thing.weight")
        self.assertEqual(out["model.layers.0.self_attn.q_proj.weight"], "blk.0.attn_q.weight")

    def test_strict_rejects_unknown_suffix(self):
        with self.assertRaises(nc.CanonicalizeError):
            nc.canonicalize_name("model.layers.0.self_attn.something_new.weight")

    def test_strict_rejects_missing_suffix(self):
        with self.assertRaises(nc.CanonicalizeError):
            nc.canonicalize_name("model.layers.0.self_attn.q_proj")

    def test_strict_rejects_unknown_canonical_role(self):
        with self.assertRaises(nc.CanonicalizeError):
            nc.canonicalize_name("blk.0.made_up_role.weight")

    def test_empty_or_blank_name_rejected(self):
        for bad in ("", "   ", None):
            with self.assertRaises(nc.CanonicalizeError):
                nc.canonicalize_name(bad)  # type: ignore[arg-type]

    def test_unknown_expert_projection_rejected(self):
        with self.assertRaises(nc.CanonicalizeError):
            nc.canonicalize_name("model.layers.0.mlp.experts.1.tofu_proj.weight")


class DetectFormatTests(unittest.TestCase):
    def test_gguf_list_detected(self):
        self.assertEqual(nc.detect_format(["blk.0.attn_q.weight", "token_embd.weight"]), "gguf")

    def test_hf_list_detected(self):
        self.assertEqual(
            nc.detect_format(["model.layers.0.self_attn.q_proj.weight", "lm_head.weight"]),
            "hf")

    def test_empty_and_mixed_lists_unknown(self):
        self.assertEqual(nc.detect_format([]), "unknown")
        self.assertEqual(
            nc.detect_format(["blk.0.attn_q.weight", "model.layers.0.mlp.up_proj.weight"]),
            "unknown")


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = nc.main()
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS3-038-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-038-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
