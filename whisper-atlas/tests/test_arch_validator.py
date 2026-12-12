"""Tests for atlas/arch/validator.py (ATLAS-083).

    python tests/test_arch_validator.py   ->  ATLAS_083_ARCH_VALIDATOR PASS
"""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "atlas").is_dir():  # a copied script (mutation runner) can still find the project
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_atlas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

import importlib.util  # noqa: E402

_SIBLING = Path(__file__).resolve().parent / "validator.py"
if _SIBLING.is_file():
    # Mutation harness: the (mutated) source sits next to a copy of this test. Load THAT file,
    # registered under its real dotted name, so the tests exercise exactly the mutated code.
    import atlas.arch  # noqa: E402,F401  (parent package must exist first)

    _spec = importlib.util.spec_from_file_location("atlas.arch.validator", str(_SIBLING))
    V = importlib.util.module_from_spec(_spec)
    sys.modules["atlas.arch.validator"] = V
    _spec.loader.exec_module(V)
else:
    from atlas.arch import validator as V  # noqa: E402
from atlas.backends.torch_kv_cache import SessionKVCache  # noqa: E402
from atlas.errors import InvalidModelError  # noqa: E402
from atlas.interfaces import TensorInfo  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402
from atlas.sources.safetensors_source import SafetensorsTensorSource  # noqa: E402

LLAMA_DIR = ROOT / "fixtures" / "golden_llama_tiny"
QWEN_DIR = ROOT / "fixtures" / "golden_qwen2_tiny"
LLAMA_ST = LLAMA_DIR / "single_safetensors" / "model.safetensors"
LLAMA_CFG = json.loads((LLAMA_DIR / "single_safetensors" / "config.json").read_text())


def model(d=64, h=4, kv=2, layers=2, ff=128, vocab=256, tie=False, bias=False, hf=True):
    """Shape table for a llama-style model (torch order), HF or GGUF names."""
    hd = d // h
    t = {}

    def put(hf_name, gguf_name, shape):
        t[hf_name if hf else gguf_name] = tuple(shape)

    put("model.embed_tokens.weight", "token_embd.weight", (vocab, d))
    put("model.norm.weight", "output_norm.weight", (d,))
    if not tie:
        put("lm_head.weight", "output.weight", (vocab, d))
    for i in range(layers):
        p, b = f"model.layers.{i}.", f"blk.{i}."
        put(p + "input_layernorm.weight", b + "attn_norm.weight", (d,))
        put(p + "post_attention_layernorm.weight", b + "ffn_norm.weight", (d,))
        put(p + "self_attn.q_proj.weight", b + "attn_q.weight", (h * hd, d))
        put(p + "self_attn.k_proj.weight", b + "attn_k.weight", (kv * hd, d))
        put(p + "self_attn.v_proj.weight", b + "attn_v.weight", (kv * hd, d))
        put(p + "self_attn.o_proj.weight", b + "attn_output.weight", (d, h * hd))
        put(p + "mlp.gate_proj.weight", b + "ffn_gate.weight", (ff, d))
        put(p + "mlp.up_proj.weight", b + "ffn_up.weight", (ff, d))
        put(p + "mlp.down_proj.weight", b + "ffn_down.weight", (d, ff))
        if bias:
            put(p + "self_attn.q_proj.bias", b + "attn_q.bias", (h * hd,))
            put(p + "self_attn.k_proj.bias", b + "attn_k.bias", (kv * hd,))
            put(p + "self_attn.v_proj.bias", b + "attn_v.bias", (kv * hd,))
    return t


CFG = {"model_type": "llama", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
       "num_key_value_heads": 2, "intermediate_size": 128, "vocab_size": 256}


def codes(report):
    return sorted({i.code for i in report.errors})


class GoldenFixtureTests(unittest.TestCase):
    def test_golden_llama_and_qwen2_safetensors_validate(self):
        # qwen2 carries 6 extra q/k/v bias tensors (3 per layer), so 27 vs llama's 21.
        for path, n_tensors in ((LLAMA_ST, 21), (QWEN_DIR / "single_safetensors" / "model.safetensors", 27)):
            with SafetensorsTensorSource(path) as src:
                rep = V.validate_source(src)
            self.assertTrue(rep.ok, rep.summary())
            self.assertEqual(rep.tensors_checked, n_tensors)
            self.assertEqual(rep.hyper["head_dim"], 16)
            self.assertEqual((rep.hyper["n_layers"], rep.hyper["n_kv_heads"]), (2, 2))

    def test_arch_is_inferred_from_the_source(self):
        with SafetensorsTensorSource(QWEN_DIR / "single_safetensors" / "model.safetensors") as src:
            self.assertEqual(V.validate_source(src).arch, "qwen2")
        with SafetensorsTensorSource(LLAMA_ST) as src:
            self.assertEqual(V.validate_source(src).arch, "llama")

    def test_golden_gguf_validates_through_the_real_source(self):
        with GgufTensorSource(LLAMA_DIR / "model_f32.gguf") as src:
            rep = V.validate_source(src)
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.arch, "llama")
        self.assertEqual(rep.hyper["vocab"], 256)

    def test_cli_main_exit_codes_and_token(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(V.main([str(LLAMA_ST)]), 0)
        self.assertIn(V.PASS_TOKEN, out.getvalue())
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(V.main([]), 2)


class HyperparameterTests(unittest.TestCase):
    def check(self, **cfg_over):
        cfg = dict(CFG, **cfg_over)
        return V.validate_architecture(cfg, model(d=cfg_over.get("hidden_size", 64), h=4, kv=2))

    def test_clean_synthetic_model_passes(self):
        rep = V.validate_architecture(CFG, model())
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.hyper, {"d_model": 64, "n_layers": 2, "n_heads": 4, "n_kv_heads": 2, "ff": 128,
                                     "vocab": 256, "head_dim": 16})

    def test_d_model_not_divisible_by_heads(self):
        rep = V.validate_architecture(dict(CFG, hidden_size=66), {})
        self.assertIn("D_MODEL_NOT_DIVISIBLE", codes(rep))
        self.assertNotIn("head_dim", rep.hyper)

    def test_odd_head_dim(self):
        rep = V.validate_architecture(dict(CFG, hidden_size=60), {})
        self.assertIn("ODD_HEAD_DIM", codes(rep))
        self.assertEqual(rep.hyper["head_dim"], 15)
        self.assertIn("ODD_HEAD_DIM", codes(V.validate_architecture(dict(CFG, head_dim=7), {})))

    def test_even_head_dim_boundary(self):
        self.assertNotIn("ODD_HEAD_DIM", codes(V.validate_architecture(dict(CFG, hidden_size=64), {})))
        self.assertNotIn("ODD_HEAD_DIM", codes(V.validate_architecture(dict(CFG, head_dim=2), {})))

    def test_kv_heads_must_divide_heads(self):
        self.assertIn("KV_HEADS_NOT_DIVIDING", codes(V.validate_architecture(dict(CFG, num_key_value_heads=3), {})))
        self.assertIn("KV_HEADS_EXCEED_HEADS", codes(V.validate_architecture(dict(CFG, num_key_value_heads=8), {})))
        self.assertNotIn("KV_HEADS_NOT_DIVIDING", codes(V.validate_architecture(dict(CFG, num_key_value_heads=4), {})))
        self.assertNotIn("KV_HEADS_NOT_DIVIDING", codes(V.validate_architecture(dict(CFG, num_key_value_heads=1), {})))

    def test_kv_heads_default_to_mha(self):
        cfg = {k: v for k, v in CFG.items() if k != "num_key_value_heads"}
        rep = V.validate_architecture(cfg, model(kv=4))
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.hyper["n_kv_heads"], 4)

    def test_missing_fields_are_all_reported_at_once(self):
        rep = V.validate_architecture({}, {})
        self.assertTrue({"MISSING_FIELD", "MISSING_ARCH"} <= set(codes(rep)))
        missing = {i.field for i in rep.errors if i.code == "MISSING_FIELD"}
        self.assertEqual(missing, {"d_model", "n_layers", "n_heads"})

    def test_bad_hyperparameter_values(self):
        for bad in (0, -4, 4.0, "4", True, None):
            rep = V.validate_architecture(dict(CFG, num_attention_heads=bad), {})
            self.assertIn("BAD_HYPERPARAM", codes(rep), f"value {bad!r} accepted")
        self.assertIn("BAD_HYPERPARAM", codes(V.validate_architecture(dict(CFG, num_hidden_layers=0), {})))

    def test_gguf_style_metadata_keys(self):
        cfg = {"general.architecture": "llama", "llama.embedding_length": 64, "llama.block_count": 2,
               "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2, "llama.feed_forward_length": 128}
        rep = V.validate_architecture(cfg, model(hf=False), shape_order="torch")
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.hyper["n_kv_heads"], 2)

    def test_explicit_head_dim_needs_no_divisibility(self):
        cfg = dict(CFG, head_dim=24)  # 4 heads * 24 = 96 != 64: legal when head_dim is explicit
        t = model()
        for i in range(2):
            t[f"model.layers.{i}.self_attn.q_proj.weight"] = (96, 64)
            t[f"model.layers.{i}.self_attn.k_proj.weight"] = (48, 64)
            t[f"model.layers.{i}.self_attn.v_proj.weight"] = (48, 64)
            t[f"model.layers.{i}.self_attn.o_proj.weight"] = (64, 96)
        rep = V.validate_architecture(cfg, t)
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.hyper["head_dim"], 24)


class ArchitectureTests(unittest.TestCase):
    def test_unsupported_and_inferred_architectures(self):
        rep = V.validate_architecture(dict(CFG, model_type="mamba"), model())
        self.assertIn("UNSUPPORTED_ARCH", codes(rep))
        cfg = {k: v for k, v in CFG.items() if k != "model_type"}
        self.assertEqual(V.validate_architecture(dict(cfg, architectures=["Qwen2ForCausalLM"]), model()).arch, "qwen2")
        self.assertEqual(V.validate_architecture(cfg, model(), arch="Mistral").arch, "mistral")
        self.assertIn("MISSING_ARCH", codes(V.validate_architecture(cfg, model())))


class LayerCountTests(unittest.TestCase):
    def test_config_claims_more_layers_than_tensors(self):
        rep = V.validate_architecture(dict(CFG, num_hidden_layers=3), model(layers=2))
        self.assertIn("LAYER_COUNT_MISMATCH", codes(rep))
        self.assertIn("MISSING_TENSOR", codes(rep))
        self.assertTrue(any("layer(s) [2]" in i.message for i in rep.errors))

    def test_tensors_for_more_layers_than_config(self):
        rep = V.validate_architecture(dict(CFG, num_hidden_layers=1), model(layers=2))
        self.assertIn("UNEXPECTED_LAYER", codes(rep))

    def test_hole_in_the_layer_sequence(self):
        t = model(layers=3)
        t = {k: v for k, v in t.items() if ".layers.1." not in k}
        rep = V.validate_architecture(dict(CFG, num_hidden_layers=3), t)
        self.assertIn("LAYER_COUNT_MISMATCH", codes(rep))
        self.assertTrue(any("layer(s) [1]" in i.message for i in rep.errors))

    def test_no_layer_tensors_at_all(self):
        rep = V.validate_architecture(dict(CFG), {"model.embed_tokens.weight": (256, 64)})
        self.assertIn("LAYER_COUNT_MISMATCH", codes(rep))


class RequiredTensorTests(unittest.TestCase):
    def test_every_single_removed_tensor_is_caught_and_named(self):
        with SafetensorsTensorSource(LLAMA_ST) as src:
            infos = src.list_tensors()
        self.assertEqual(len(infos), 21)
        for victim in infos:
            rest = [t for t in infos if t.name != victim.name]
            rep = V.validate_architecture(LLAMA_CFG, rest)
            self.assertFalse(rep.ok, f"removing {victim.name} was not detected")
            msg = " ".join(i.message for i in rep.errors if i.code == "MISSING_TENSOR")
            self.assertIn(victim.name, msg)

    def test_every_single_wrong_shape_is_caught_and_named(self):
        with SafetensorsTensorSource(LLAMA_ST) as src:
            infos = src.list_tensors()
        for victim in infos:
            shapes = {t.name: tuple(t.shape) for t in infos}
            shapes[victim.name] = tuple(d + 1 for d in victim.shape)
            rep = V.validate_architecture(LLAMA_CFG, shapes)
            hit = [i for i in rep.errors if i.code == "SHAPE_MISMATCH" and i.tensor == victim.name]
            self.assertEqual(len(hit), 1, f"{victim.name}: {rep.summary()}")
            self.assertEqual(hit[0].actual, shapes[victim.name])

    def test_output_head_rules(self):
        no_head = model(tie=True)
        self.assertTrue(V.validate_architecture(dict(CFG, tie_word_embeddings=True), no_head).ok)
        rep = V.validate_architecture(dict(CFG, tie_word_embeddings=False), no_head)
        self.assertIn("MISSING_TENSOR", codes(rep))
        self.assertIn("MISSING_TENSOR", codes(V.validate_architecture(CFG, no_head)))  # HF, unspecified: strict
        gguf_rep = V.validate_architecture(CFG, model(tie=True, hf=False))  # GGUF names, unspecified: implicit tie
        self.assertTrue(gguf_rep.ok, gguf_rep.summary())
        self.assertTrue(any("tied" in n for n in gguf_rep.notes))

    def test_missing_list_is_capped_but_counted(self):
        rep = V.validate_architecture(dict(CFG, num_hidden_layers=40), model(layers=1))
        miss = next(i for i in rep.errors if i.code == "MISSING_TENSOR")
        self.assertIn("more)", miss.message)
        self.assertEqual(len(miss.actual), 12)


class ShapeTests(unittest.TestCase):
    def test_embedding_and_head_vocab_must_agree(self):
        t = model()
        t["lm_head.weight"] = (255, 64)
        rep = V.validate_architecture(CFG, t)
        bad = [i for i in rep.errors if i.code == "SHAPE_MISMATCH"]
        self.assertEqual([i.tensor for i in bad], ["lm_head.weight"])
        self.assertEqual(bad[0].expected, (256, 64))

    def test_projection_shape_errors_carry_expected_and_actual(self):
        t = model()
        t["model.layers.1.self_attn.k_proj.weight"] = (64, 64)  # kv=2 -> should be (32, 64)
        rep = V.validate_architecture(CFG, t)
        (bad,) = [i for i in rep.errors if i.code == "SHAPE_MISMATCH"]
        self.assertEqual((bad.expected, bad.actual), ((32, 64), (64, 64)))
        self.assertEqual(bad.tensor, "model.layers.1.self_attn.k_proj.weight")

    def test_ff_inferred_from_weights_and_cross_checked(self):
        cfg = {k: v for k, v in CFG.items() if k != "intermediate_size"}
        rep = V.validate_architecture(cfg, model())
        self.assertTrue(rep.ok, rep.summary())
        self.assertTrue(any("inferred" in n for n in rep.notes))
        t = model()
        t["model.layers.1.mlp.up_proj.weight"] = (96, 64)
        self.assertIn("SHAPE_MISMATCH", codes(V.validate_architecture(cfg, t)))

    def test_biases_are_optional_but_checked_when_present(self):
        self.assertTrue(V.validate_architecture(dict(CFG, model_type="qwen2"), model(bias=True)).ok)
        t = model(bias=True)
        t["model.layers.0.self_attn.q_proj.bias"] = (7,)
        rep = V.validate_architecture(dict(CFG, model_type="qwen2"), t)
        self.assertEqual([i.tensor for i in rep.errors], ["model.layers.0.self_attn.q_proj.bias"])

    def test_ggml_reversed_shape_order(self):
        reversed_shapes = {k: tuple(reversed(v)) for k, v in model(hf=False).items()}
        self.assertTrue(V.validate_architecture(CFG, reversed_shapes, shape_order="ggml").ok)
        self.assertTrue(V.validate_architecture(CFG, reversed_shapes, shape_order="auto").ok)
        self.assertFalse(V.validate_architecture(CFG, reversed_shapes, shape_order="torch").ok)
        rep = V.validate_architecture(CFG, reversed_shapes, shape_order="auto")
        self.assertEqual(rep.shape_order, "ggml")
        with self.assertRaises(ValueError):
            V.validate_architecture(CFG, {}, shape_order="sideways")


class TensorListTests(unittest.TestCase):
    def test_unknown_tensor_is_a_warning_not_an_error(self):
        t = model()
        t["model.rotary_emb.weird_extra"] = (3,)
        rep = V.validate_architecture(CFG, t)
        self.assertTrue(rep.ok)
        self.assertEqual([w.code for w in rep.warnings], ["UNKNOWN_TENSOR"])

    def test_hf_and_gguf_names_of_one_tensor_collide(self):
        t = model()
        t["token_embd.weight"] = (256, 64)
        self.assertIn("DUPLICATE_TENSOR", codes(V.validate_architecture(CFG, t)))

    def test_input_forms_are_equivalent(self):
        base = V.validate_architecture(CFG, model())
        infos = [TensorInfo(name=n, shape=s, dtype="F32", offset=0, nbytes=0, shard_path="x") for n, s in model().items()]
        as_dicts = {n: {"shape": list(s)} for n, s in model().items()}
        self.assertEqual(V.validate_architecture(CFG, infos).hyper, base.hyper)
        self.assertTrue(V.validate_architecture(CFG, infos).ok)
        self.assertTrue(V.validate_architecture(CFG, as_dicts).ok)
        self.assertTrue(V.validate_architecture(CFG, iter(infos)).ok)

    def test_unusable_tensor_entries(self):
        rep = V.validate_architecture(CFG, {"model.embed_tokens.weight": None})
        self.assertIn("BAD_TENSOR_LIST", codes(rep))
        rep = V.validate_architecture(CFG, [{"shape": (1,)}])
        self.assertIn("BAD_TENSOR_LIST", codes(rep))

    def test_many_problems_are_reported_together(self):
        t = model()
        del t["model.layers.1.self_attn.v_proj.weight"]
        t["model.norm.weight"] = (65,)
        rep = V.validate_architecture(dict(CFG, hidden_size=64, num_key_value_heads=3), t)
        self.assertTrue({"KV_HEADS_NOT_DIVIDING", "MISSING_TENSOR", "SHAPE_MISMATCH"} <= set(codes(rep)), codes(rep))


class RaisingApiTests(unittest.TestCase):
    def test_require_valid_returns_report_or_raises_typed_error(self):
        self.assertTrue(V.require_valid(CFG, model()).ok)
        bad = model()
        del bad["model.embed_tokens.weight"]
        with self.assertRaises(V.ArchValidationError) as ctx:
            V.require_valid(CFG, bad)
        err = ctx.exception
        self.assertIsInstance(err, InvalidModelError)
        self.assertEqual((err.code, err.subsystem), ("INVALID_MODEL", "MODEL"))
        self.assertIn("model.embed_tokens.weight", err.cause)
        self.assertFalse(err.report.ok)

    def test_kv_geometry_only_for_valid_reports(self):
        rep = V.validate_architecture(CFG, model())
        self.assertEqual(V.kv_geometry(rep), {"n_layers": 2, "n_kv_heads": 2, "head_dim": 16})
        with self.assertRaises(V.ArchValidationError):
            V.kv_geometry(V.validate_architecture({}, {}))

    def test_guarded_allocate_never_calls_allocator_on_invalid_model(self):
        calls = []
        bad = model(layers=1)
        with self.assertRaises(V.ArchValidationError):
            V.guarded_allocate(CFG, bad, lambda g: calls.append(g))
        self.assertEqual(calls, [])
        out = V.guarded_allocate(CFG, model(), lambda g: calls.append(g) or "allocated")
        self.assertEqual((out, calls), ("allocated", [{"n_layers": 2, "n_kv_heads": 2, "head_dim": 16}]))

    def test_issues_are_immutable_so_findings_cannot_be_edited_after_the_fact(self):
        import dataclasses
        rep = V.validate_architecture(dict(CFG, hidden_size=66), {})
        issue = rep.errors[0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            issue.severity = "warn"
        with self.assertRaises(dataclasses.FrozenInstanceError):
            issue.code = "OK"
        self.assertEqual(issue.severity, "error")

    def test_summary_truncates_long_error_lists_at_the_limit(self):
        t = model()
        for i in range(2):  # 7 shape errors
            for part in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if (i, part) != (1, "o_proj"):
                    t[f"model.layers.{i}.self_attn.{part}.weight"] = (3, 3)
        rep = V.validate_architecture(CFG, t)
        self.assertEqual(len(rep.errors), 7)
        self.assertEqual(rep.summary(), rep.summary(limit=5))
        self.assertTrue(rep.summary().startswith("7 error(s): "))
        self.assertTrue(rep.summary().endswith("(+2 more)"))
        self.assertEqual(rep.summary(limit=7).count(";"), 6)
        self.assertNotIn("more)", rep.summary(limit=7))
        self.assertIn("(+6 more)", rep.summary(limit=1))
        self.assertEqual(V.validate_architecture(CFG, model()).summary(), "ok")

    def test_report_serialises_to_json(self):
        rep = V.validate_architecture(dict(CFG, num_hidden_layers=3), model())
        data = json.loads(json.dumps(rep.to_dict(), default=str))
        self.assertFalse(data["ok"])
        self.assertTrue(any(e["code"] == "LAYER_COUNT_MISMATCH" for e in data["errors"]))
        self.assertTrue(rep.summary().startswith(f"{len(rep.errors)} error(s)"))


class IncompleteFixtureAcceptanceTests(unittest.TestCase):
    """Acceptance: an incomplete REAL fixture fails cleanly before the KV cache is allocated."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="atlas083_"))
        tensors = load_file(str(LLAMA_ST))
        cls.complete = cls.tmp / "complete" / "model.safetensors"
        cls.incomplete = cls.tmp / "incomplete" / "model.safetensors"
        for path, drop in ((cls.complete, ()), (cls.incomplete, ("model.layers.1.self_attn.k_proj.weight",
                                                                  "model.layers.1.self_attn.v_proj.weight"))):
            path.parent.mkdir(parents=True)
            save_file({k: v for k, v in tensors.items() if k not in drop}, str(path))
            shutil.copy(LLAMA_DIR / "single_safetensors" / "config.json", path.parent / "config.json")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def allocator(self, geom):
        return SessionKVCache(max_seq_len=64, device="cpu", dtype=torch.float32, **geom)

    def test_incomplete_fixture_fails_before_any_kv_allocation(self):
        with SafetensorsTensorSource(self.incomplete) as src:
            cfg = src.metadata()["config"]
            tensors = src.list_tensors()
            self.assertEqual(len(tensors), 19)
            real_init = SessionKVCache.__init__
            with mock.patch.object(SessionKVCache, "__init__", autospec=True, side_effect=real_init) as init_spy, \
                    mock.patch("torch.empty", wraps=torch.empty) as empty_spy:
                with self.assertRaises(V.ArchValidationError) as ctx:
                    V.guarded_allocate(cfg, tensors, self.allocator)
            self.assertEqual(init_spy.call_count, 0, "KV cache constructor must not run")
            self.assertEqual(empty_spy.call_count, 0, "no tensor memory may be allocated")
        report = ctx.exception.report
        self.assertEqual(codes(report), ["MISSING_TENSOR"])
        self.assertIn("model.layers.1.self_attn.k_proj.weight", report.errors[0].message)
        self.assertIn("model.layers.1.self_attn.v_proj.weight", report.errors[0].message)

    def test_complete_fixture_allocates_exactly_the_validated_geometry(self):
        with SafetensorsTensorSource(self.complete) as src:
            cfg, tensors = src.metadata()["config"], src.list_tensors()
            real_init = SessionKVCache.__init__
            with mock.patch.object(SessionKVCache, "__init__", autospec=True, side_effect=real_init) as init_spy:
                cache = V.guarded_allocate(cfg, tensors, self.allocator)
        self.assertEqual(init_spy.call_count, 1)
        with cache:
            self.assertEqual(cache.nbytes, 2 * 2 * 2 * 64 * 16 * 4)  # layers * (k+v) * kv_heads * seq * hd * f32
            self.assertEqual((cache.n_layers, cache.n_kv_heads, cache.head_dim), (2, 2, 16))

    def test_cli_exit_codes_on_real_files(self):
        with contextlib.redirect_stdout(io.StringIO()) as good:
            self.assertEqual(V.main([str(self.complete)]), 0)
        self.assertIn(V.PASS_TOKEN, good.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as bad:
            self.assertEqual(V.main([str(self.incomplete)]), 1)
        self.assertNotIn(V.PASS_TOKEN, bad.getvalue())
        self.assertIn("MISSING_TENSOR", bad.getvalue())


if __name__ == "__main__":
    result = unittest.main(verbosity=1, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 40:
        print("ATLAS_083_ARCH_VALIDATOR PASS")
        sys.exit(0)
    sys.exit(1)
