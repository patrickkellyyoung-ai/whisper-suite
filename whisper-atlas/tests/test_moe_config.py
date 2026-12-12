"""Tests for atlas/moe/config.py (ATLAS-361).

    python tests/test_moe_config.py   ->  ATLAS_361_MOE_CONFIG PASS
(also runs under ``pytest tests/test_moe_config.py``).
"""
import contextlib
import dataclasses
import importlib.util
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "atlas").is_dir():  # copied by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_atlas"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "config.py"
if _SIBLING.is_file():  # mutation harness: exercise the mutated sibling under its real dotted name
    import atlas.moe  # noqa: F401

    _spec = importlib.util.spec_from_file_location("atlas.moe.config", str(_SIBLING))
    C = importlib.util.module_from_spec(_spec)
    sys.modules["atlas.moe.config"] = C
    _spec.loader.exec_module(C)
else:
    from atlas.moe import config as C
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

U32, F32, BOOL, STR = 4, 6, 7, 8


def kv(key, vtype, value):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    body = {U32: lambda: struct.pack("<I", value), F32: lambda: struct.pack("<f", value),
            BOOL: lambda: struct.pack("<?", value), STR: lambda: s(value)}[vtype]()
    return s(key) + struct.pack("<I", vtype) + body


def write_gguf(path, arch, pairs):
    """Valid GGUF v3 with one tiny F32 tensor so the real source accepts it."""
    items = [kv("general.architecture", STR, arch)] + [kv(k, t, v) for k, t, v in pairs]
    head = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 1, len(items)))
    for it in items:
        head += it
    name = b"blk.0.ffn_gate_inp.weight"
    head += struct.pack("<Q", len(name)) + name + struct.pack("<I", 1) + struct.pack("<Q", 4)
    head += struct.pack("<IQ", 0, 0)
    while len(head) % 32:
        head += b"\0"
    head += struct.pack("<4f", 1, 2, 3, 4)
    Path(path).write_bytes(bytes(head))


# (arch, kv pairs, expected MoEConfig fields)
FAMILIES = {
    "llama": ([("llama.expert_count", U32, 8), ("llama.expert_used_count", U32, 2)],
              dict(num_experts=8, top_k=2, norm_topk_prob=True, shared_experts=0, routing_func="softmax",
                   gate_bias=False)),
    "qwen2moe": ([("qwen2moe.expert_count", U32, 60), ("qwen2moe.expert_used_count", U32, 4),
                  ("qwen2moe.expert_feed_forward_length", U32, 1408),
                  ("qwen2moe.expert_shared_feed_forward_length", U32, 5632)],
                 dict(num_experts=60, top_k=4, norm_topk_prob=False, shared_experts=1, shared_ffn_dim=5632,
                      expert_ffn_dim=1408)),
    "qwen3moe": ([("qwen3moe.expert_count", U32, 128), ("qwen3moe.expert_used_count", U32, 8),
                  ("qwen3moe.expert_feed_forward_length", U32, 768)],
                 dict(num_experts=128, top_k=8, norm_topk_prob=True, shared_experts=0, expert_ffn_dim=768)),
    "deepseek2": ([("deepseek2.expert_count", U32, 64), ("deepseek2.expert_used_count", U32, 6),
                   ("deepseek2.expert_shared_count", U32, 2), ("deepseek2.expert_feed_forward_length", U32, 1408),
                   ("deepseek2.leading_dense_block_count", U32, 1), ("deepseek2.expert_weights_scale", F32, 2.5),
                   ("deepseek2.expert_weights_norm", BOOL, False), ("deepseek2.expert_gating_func", U32, 1),
                   ("deepseek2.expert_group_count", U32, 8), ("deepseek2.expert_group_used_count", U32, 3)],
                  dict(num_experts=64, top_k=6, shared_experts=2, expert_ffn_dim=1408, first_dense_layers=1,
                       routed_scale=2.5, norm_topk_prob=False, routing_func="softmax", n_group=8, topk_group=3,
                       gate_bias=False)),
    "olmoe": ([("olmoe.expert_count", U32, 64), ("olmoe.expert_used_count", U32, 8)],
              dict(num_experts=64, top_k=8, norm_topk_prob=False)),
    "granitemoe": ([("granitemoe.expert_count", U32, 40), ("granitemoe.expert_used_count", U32, 8)],
                   dict(num_experts=40, top_k=8, norm_topk_prob=True)),
    "phimoe": ([("phimoe.expert_count", U32, 16), ("phimoe.expert_used_count", U32, 2)],
                dict(num_experts=16, top_k=2, norm_topk_prob=True)),
    "gpt-oss": ([("gpt-oss.expert_count", U32, 32), ("gpt-oss.expert_used_count", U32, 4)],
                 dict(num_experts=32, top_k=4, norm_topk_prob=True, gate_bias=True, routing_func="softmax")),
}


class GgufFamilyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="atlas361_"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def parse_file(self, arch, pairs):
        path = self.tmp / f"{arch.replace('-', '_')}.gguf"
        write_gguf(path, arch, pairs)
        with GgufTensorSource(path) as src:
            meta = src.metadata()
        return meta, C.maybe_from_gguf(meta)

    def test_there_are_exactly_eight_families_and_all_are_covered(self):
        self.assertEqual(set(C.MOE_FAMILIES), set(FAMILIES))
        self.assertEqual(len(FAMILIES), 8)

    def test_each_family_parses_from_a_real_gguf_file(self):
        for arch, (pairs, expected) in FAMILIES.items():
            with self.subTest(arch=arch):
                meta, cfg = self.parse_file(arch, pairs)
                self.assertTrue(C.is_moe_gguf(meta))
                self.assertIsNotNone(cfg)
                self.assertEqual(cfg.arch, arch)
                for field, want in expected.items():
                    self.assertEqual(getattr(cfg, field), want, f"{arch}.{field}")

    def test_deepseek_v3_sigmoid_gate_carries_a_bias(self):
        pairs = [(k, t, v) for k, t, v in FAMILIES["deepseek2"][0] if not k.endswith("gating_func")]
        pairs.append(("deepseek2.expert_gating_func", U32, 2))
        _, cfg = self.parse_file("deepseek2", pairs)
        self.assertEqual((cfg.routing_func, cfg.gate_bias), ("sigmoid", True))
        self.assertTrue(cfg.is_grouped)
        self.assertEqual(cfg.experts_per_group, 8)

    def test_dense_model_is_not_moe(self):
        _, cfg = self.parse_file("llama", [("llama.block_count", U32, 2)])
        self.assertIsNone(cfg)
        with self.assertRaises(C.MoEConfigError) as ctx:
            C.from_gguf_metadata({"general.architecture": "llama"})
        self.assertIn("not a MoE model", str(ctx.exception))

    def test_real_golden_dense_gguf_is_not_moe(self):
        with GgufTensorSource(ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf") as src:
            self.assertFalse(C.is_moe_gguf(src.metadata()))
            self.assertIsNone(C.maybe_from_gguf(src.metadata()))

    def test_cli_on_real_files(self):
        path = self.tmp / "cli.gguf"
        write_gguf(path, "qwen3moe", FAMILIES["qwen3moe"][0])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(C.main([str(path)]), 0)
        text = out.getvalue()
        self.assertIn(C.PASS_TOKEN, text)
        parsed = json.loads(text.split("\nATLAS")[0])
        self.assertIs(parsed["moe"], True)
        self.assertEqual(parsed["config"]["num_experts"], 128)
        dense = self.tmp / "dense.gguf"
        write_gguf(dense, "llama", [("llama.block_count", U32, 2)])
        with contextlib.redirect_stdout(io.StringIO()) as o2:
            self.assertEqual(C.main([str(dense)]), 1)
        self.assertNotIn(C.PASS_TOKEN, o2.getvalue())
        self.assertEqual(json.loads(o2.getvalue()), {"moe": False, "path": str(dense)})
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(C.main([]), 2)


class GgufMetadataEdgeTests(unittest.TestCase):
    BASE = {"general.architecture": "qwen3moe", "qwen3moe.expert_count": 8, "qwen3moe.expert_used_count": 2}

    def bad(self, **over):
        meta = dict(self.BASE)
        meta.update({f"qwen3moe.{k}" if "." not in k else k: v for k, v in over.items()})
        return meta

    def test_aliases_and_case(self):
        for alias, fam in (("mixtral", "llama"), ("GPT_OSS", "gpt-oss"), ("deepseek_v2", "deepseek2")):
            meta = {"general.architecture": alias, f"{fam}.expert_count": 4, f"{fam}.expert_used_count": 2}
            self.assertEqual(C.from_gguf_metadata(meta).arch, fam)

    def test_unknown_architecture_uses_generic_defaults(self):
        meta = {"general.architecture": "newmoe", "newmoe.expert_count": 16, "newmoe.expert_used_count": 4}
        cfg = C.from_gguf_metadata(meta)
        self.assertEqual((cfg.arch, cfg.norm_topk_prob, cfg.routing_func, cfg.gate_bias),
                         ("newmoe", True, "softmax", False))

    def test_missing_pieces_name_the_field(self):
        cases = [({"qwen3moe.expert_count": 8}, "qwen3moe.expert_used_count"),
                 ({"general.architecture": 5}, "general.architecture"),
                 ({}, "general.architecture")]
        for meta, field in cases:
            with self.assertRaises(C.MoEConfigError) as ctx:
                C.from_gguf_metadata(meta if "general.architecture" in meta or not meta
                                     else {"general.architecture": "qwen3moe", **meta})
            self.assertEqual(ctx.exception.field, field, str(meta))

    def test_impossible_values_are_rejected_not_clamped(self):
        cases = [dict(expert_used_count=9), dict(expert_used_count=0), dict(expert_count=1, expert_used_count=1),
                 dict(expert_count=True), dict(expert_count=8.0), dict(expert_count=-8),
                 dict(expert_gating_func=3), dict(expert_gating_func=0), dict(expert_gating_func="softmax"),
                 dict(expert_weights_norm="yes"), dict(expert_weights_norm=2),
                 dict(expert_weights_scale=True), dict(expert_weights_scale=0), dict(expert_weights_scale=-1.0),
                 dict(expert_group_count=3), dict(expert_group_count=4, expert_group_used_count=5),
                 dict(expert_group_count=4, expert_group_used_count=1, expert_used_count=3),
                 dict(expert_feed_forward_length=0), dict(expert_shared_count=-1), dict(leading_dense_block_count=-1)]
        for over in cases:
            with self.subTest(over=over), self.assertRaises(C.MoEConfigError):
                C.from_gguf_metadata(self.bad(**over))

    def test_valid_boundaries_accepted(self):
        cases = [(dict(expert_used_count=8), ("num_experts", 8), ("top_k", 8)),
                 (dict(expert_used_count=1), ("num_experts", 8), ("top_k", 1)),
                 (dict(expert_count=2, expert_used_count=1), ("num_experts", 2), ("top_k", 1)),
                 (dict(expert_group_count=8, expert_group_used_count=8, expert_used_count=8),
                  ("n_group", 8), ("topk_group", 8)),
                 (dict(expert_weights_scale=1), ("routed_scale", 1.0), ("routing_func", "softmax"))]
        for over, (f1, v1), (f2, v2) in cases:
            with self.subTest(over=over):
                cfg = C.from_gguf_metadata(self.bad(**over))
                self.assertEqual(getattr(cfg, f1), v1)
                self.assertEqual(getattr(cfg, f2), v2)

    def test_int_encoded_norm_flag_and_scale_type(self):
        self.assertFalse(C.from_gguf_metadata(self.bad(expert_weights_norm=0)).norm_topk_prob)
        self.assertTrue(C.from_gguf_metadata(self.bad(expert_weights_norm=1)).norm_topk_prob)
        self.assertIsInstance(C.from_gguf_metadata(self.bad(expert_weights_scale=3)).routed_scale, float)

    def test_explicit_norm_overrides_family_default(self):
        self.assertFalse(C.from_gguf_metadata(self.bad(expert_weights_norm=False)).norm_topk_prob)  # qwen3moe default True
        meta = {"general.architecture": "olmoe", "olmoe.expert_count": 8, "olmoe.expert_used_count": 2,
                "olmoe.expert_weights_norm": True}
        self.assertTrue(C.from_gguf_metadata(meta).norm_topk_prob)  # olmoe default False

    def test_is_moe_gguf_never_raises(self):
        for meta in ({}, {"general.architecture": None}, {"general.architecture": "llama", "llama.expert_count": "8"},
                     {"general.architecture": "llama", "llama.expert_count": True},
                     {"general.architecture": "llama", "llama.expert_count": 1}):
            self.assertFalse(C.is_moe_gguf(meta), meta)
        self.assertTrue(C.is_moe_gguf({"general.architecture": "llama", "llama.expert_count": 2}))


class FamilyDefaultTests(unittest.TestCase):
    """Facts GGUF does not store are decided by the per-family table - pin every cell of it."""

    TABLE = {  # arch: (norm_topk_prob, routing_func, gate_bias, has_shared)
        "llama": (True, "softmax", False, False), "qwen2moe": (False, "softmax", False, True),
        "qwen3moe": (True, "softmax", False, False), "deepseek2": (False, "softmax", False, False),
        "olmoe": (False, "softmax", False, False), "granitemoe": (True, "softmax", False, False),
        "phimoe": (True, "softmax", False, False), "gpt-oss": (True, "softmax", True, False)}

    def test_family_table_cells(self):
        for arch, (norm, route, bias, shared) in self.TABLE.items():
            fam = C.MOE_FAMILIES[arch]
            self.assertEqual((fam.norm_topk_prob, fam.routing_func, fam.gate_bias, fam.has_shared),
                             (norm, route, bias, shared), arch)

    def test_family_rows_are_immutable(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            C.MOE_FAMILIES["llama"].norm_topk_prob = False

    def test_defaults_applied_when_gguf_omits_the_keys(self):
        for arch, (norm, route, bias, _) in self.TABLE.items():
            meta = {"general.architecture": arch, f"{arch}.expert_count": 8, f"{arch}.expert_used_count": 2}
            cfg = C.from_gguf_metadata(meta)
            self.assertEqual((cfg.norm_topk_prob, cfg.routing_func, cfg.gate_bias), (norm, route, bias), arch)

    def test_shared_expert_is_implied_only_for_qwen2moe(self):
        for arch, want in (("qwen2moe", 1), ("llama", 0), ("deepseek2", 0), ("gpt-oss", 0)):
            meta = {"general.architecture": arch, f"{arch}.expert_count": 8, f"{arch}.expert_used_count": 2,
                    f"{arch}.expert_shared_feed_forward_length": 512}
            self.assertEqual(C.from_gguf_metadata(meta).shared_experts, want, arch)
        no_ffn = {"general.architecture": "qwen2moe", "qwen2moe.expert_count": 8, "qwen2moe.expert_used_count": 2}
        self.assertEqual(C.from_gguf_metadata(no_ffn).shared_experts, 0)

    def test_explicit_shared_count_wins_over_implication(self):
        meta = {"general.architecture": "qwen2moe", "qwen2moe.expert_count": 8, "qwen2moe.expert_used_count": 2,
                "qwen2moe.expert_shared_feed_forward_length": 512, "qwen2moe.expert_shared_count": 3}
        self.assertEqual(C.from_gguf_metadata(meta).shared_experts, 3)

    def test_deepseek_without_a_gating_key_is_a_softmax_router_without_bias(self):
        meta = {"general.architecture": "deepseek2", "deepseek2.expert_count": 8, "deepseek2.expert_used_count": 2}
        cfg = C.from_gguf_metadata(meta)
        self.assertEqual((cfg.routing_func, cfg.gate_bias, cfg.norm_topk_prob), ("softmax", False, False))


class HfConfigTests(unittest.TestCase):
    def test_unknown_hf_type_uses_generic_defaults(self):
        cfg = C.from_hf_config({"model_type": "brandnew", "num_experts": 8, "num_experts_per_tok": 2})
        self.assertEqual((cfg.arch, cfg.norm_topk_prob, cfg.routing_func, cfg.gate_bias),
                         ("brandnew", True, "softmax", False))
        no_type = C.from_hf_config({"num_experts": 8, "num_experts_per_tok": 2})
        self.assertEqual((no_type.arch, no_type.gate_bias, no_type.norm_topk_prob), (None, False, True))

    def test_hf_gpt_oss_has_gate_bias_and_known_type_defaults(self):
        cfg = C.from_hf_config({"model_type": "gpt_oss", "num_local_experts": 32, "num_experts_per_tok": 4})
        self.assertEqual((cfg.arch, cfg.gate_bias, cfg.norm_topk_prob), ("gpt-oss", True, True))
        olmoe = C.from_hf_config({"model_type": "olmoe", "num_experts": 64, "num_experts_per_tok": 8})
        self.assertEqual((olmoe.norm_topk_prob, olmoe.gate_bias), (False, False))

    def test_mixtral(self):
        cfg = C.from_hf_config({"model_type": "mixtral", "num_local_experts": 8, "num_experts_per_tok": 2})
        self.assertEqual((cfg.arch, cfg.num_experts, cfg.top_k, cfg.norm_topk_prob), ("llama", 8, 2, True))

    def test_qwen2_moe_with_shared_expert(self):
        cfg = C.from_hf_config({"model_type": "qwen2_moe", "num_experts": 60, "num_experts_per_tok": 4,
                                "norm_topk_prob": False, "moe_intermediate_size": 1408,
                                "shared_expert_intermediate_size": 5632})
        self.assertEqual((cfg.arch, cfg.shared_experts, cfg.shared_ffn_dim, cfg.expert_ffn_dim, cfg.norm_topk_prob),
                         ("qwen2moe", 1, 5632, 1408, False))

    def test_deepseek_v3_sigmoid_grouped(self):
        cfg = C.from_hf_config({"model_type": "deepseek_v3", "n_routed_experts": 256, "num_experts_per_tok": 8,
                                "n_shared_experts": 1, "scoring_func": "sigmoid", "n_group": 8, "topk_group": 4,
                                "routed_scaling_factor": 2.5, "first_k_dense_replace": 3, "norm_topk_prob": True})
        self.assertEqual((cfg.routing_func, cfg.n_group, cfg.topk_group, cfg.routed_scale, cfg.first_dense_layers),
                         ("sigmoid", 8, 4, 2.5, 3))
        self.assertEqual(cfg.active_experts, 9)

    def test_missing_and_bad_hf_fields(self):
        with self.assertRaises(C.MoEConfigError):
            C.from_hf_config({"model_type": "llama"})
        with self.assertRaises(C.MoEConfigError) as ctx:
            C.from_hf_config({"num_local_experts": 8})
        self.assertEqual(ctx.exception.field, "num_experts_per_tok")
        with self.assertRaises(C.MoEConfigError):
            C.from_hf_config({"num_local_experts": 8, "num_experts_per_tok": 2, "scoring_func": "relu"})
        with self.assertRaises(C.MoEConfigError):
            C.from_hf_config({"num_local_experts": 4, "num_experts_per_tok": 9})

    def test_cli_on_hf_json(self):
        tmp = Path(tempfile.mkdtemp(prefix="atlas361_hf_"))
        try:
            p = tmp / "config.json"
            p.write_text(json.dumps({"model_type": "olmoe", "num_experts": 64, "num_experts_per_tok": 8}))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(C.main([str(p)]), 0)
            self.assertIn(C.PASS_TOKEN, out.getvalue())
            p.write_text(json.dumps({"model_type": "llama"}))
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(C.main([str(p)]), 1)
            self.assertIn("INVALID_MOE_CONFIG", err.getvalue())
            body = json.loads(err.getvalue())
            self.assertIs(body["moe"], False)
            self.assertEqual(body["error"]["field"], "num_local_experts")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class DataclassTests(unittest.TestCase):
    def cfg(self, **kw):
        return C.MoEConfig(**{**dict(num_experts=8, top_k=2), **kw})

    def test_defaults_and_derived_properties(self):
        c = self.cfg()
        self.assertEqual((c.norm_topk_prob, c.shared_experts, c.routing_func, c.n_group), (True, 0, "softmax", 1))
        self.assertEqual((c.gate_bias, c.topk_group, c.first_dense_layers, c.routed_scale, c.arch),
                         (False, 1, 0, 1.0, None))
        self.assertEqual((c.expert_ffn_dim, c.shared_ffn_dim), (None, None))
        self.assertEqual((c.active_experts, c.experts_per_group, c.is_grouped), (2, 8, False))
        self.assertAlmostEqual(c.sparsity, 0.75)
        c2 = self.cfg(num_experts=64, top_k=6, shared_experts=2, n_group=8, topk_group=3)
        self.assertEqual((c2.active_experts, c2.experts_per_group, c2.is_grouped), (8, 8, True))
        self.assertAlmostEqual(self.cfg(top_k=8).sparsity, 0.0)

    def test_frozen(self):
        c = self.cfg()
        with self.assertRaises(dataclasses.FrozenInstanceError):
            c.top_k = 5

    def test_round_trip_and_unknown_fields(self):
        c = self.cfg(shared_experts=1, shared_ffn_dim=64, routed_scale=2.5, gate_bias=True, arch="x")
        self.assertEqual(C.MoEConfig.from_dict(c.to_dict()), c)
        self.assertEqual(C.MoEConfig.from_dict(json.loads(json.dumps(c.to_dict()))), c)
        with self.assertRaises(C.MoEConfigError) as ctx:
            C.MoEConfig.from_dict({"num_experts": 8, "top_k": 2, "bogus": 1})
        self.assertEqual(ctx.exception.field, "config")

    def test_direct_construction_validates_every_field(self):
        bad = [dict(num_experts=0), dict(num_experts=True), dict(num_experts=8.0), dict(top_k=0), dict(top_k=9),
               dict(shared_experts=-1), dict(first_dense_layers=-1), dict(n_group=0), dict(n_group=3),
               dict(topk_group=0), dict(n_group=2, topk_group=3), dict(routing_func="relu"), dict(routing_func=None),
               dict(norm_topk_prob=1), dict(gate_bias="no"), dict(routed_scale=0), dict(routed_scale=float("nan")),
               dict(routed_scale=float("inf")), dict(routed_scale=True), dict(routed_scale="2"),
               dict(expert_ffn_dim=0), dict(shared_ffn_dim=-3), dict(top_k=5, n_group=4, topk_group=1)]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(C.MoEConfigError):
                self.cfg(**kw)

    def test_error_carries_structured_context(self):
        with self.assertRaises(C.MoEConfigError) as ctx:
            self.cfg(top_k=9)
        err = ctx.exception
        self.assertEqual((err.field, err.value, err.code, err.subsystem), ("top_k", 9, "INVALID_MOE_CONFIG", "MOE"))
        self.assertEqual(err.to_dict()["field"], "top_k")
        self.assertIsInstance(err, ValueError)

    def test_group_reachability_boundary(self):
        self.cfg(num_experts=64, top_k=24, n_group=8, topk_group=3)  # 3*8 = 24 reachable: ok
        with self.assertRaises(C.MoEConfigError):
            self.cfg(num_experts=64, top_k=25, n_group=8, topk_group=3)


if __name__ == "__main__":
    result = unittest.main(verbosity=1, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 25:
        print("ATLAS_361_MOE_CONFIG PASS")
        sys.exit(0)
    sys.exit(1)
