"""SILICON-095 acceptance: universal arch auto-detector & weight-name mapper.

Run: python tests/silicon/test_silicon_095_arch_mapper.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.arch_mapper import (  # noqa: E402
    WeightNameMapper, detect_architecture, detect_from_reader,
    infer_config, map_tensor_names, normalize_arch, validate_completeness,
)

DENSE_NAMES = [
    "token_embd.weight",
    "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
    "blk.0.attn_v.weight", "blk.0.attn_output.weight",
    "blk.0.ffn_norm.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
    "blk.0.ffn_down.weight",
    "blk.1.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight",
    "blk.1.attn_v.weight", "blk.1.attn_output.weight",
    "blk.1.ffn_norm.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight",
    "blk.1.ffn_down.weight",
    "output_norm.weight", "output.weight",
]

MOE_NAMES = [
    "token_embd.weight",
    "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
    "blk.0.attn_v.weight", "blk.0.attn_output.weight",
    "blk.0.ffn_norm.weight", "blk.0.ffn_gate_inp.weight",
    "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
    "blk.0.ffn_down_exps.weight",
    "output_norm.weight", "output.weight",
]


def test_normalize_arches():
    assert normalize_arch("llama") == "llama"
    assert normalize_arch("Qwen2") == "qwen2"
    assert normalize_arch("qwen3.5") == "qwen3.5"
    assert normalize_arch("deepseek-v2") == "deepseek"
    assert normalize_arch("gemma4") == "gemma4"
    assert normalize_arch("nonsense-arch") is None
    assert normalize_arch(None) is None


def test_detect_from_metadata_dense_llama():
    det = detect_architecture({"general.architecture": "llama"}, DENSE_NAMES)
    assert det.architecture == "llama" and det.source == "metadata"
    assert not det.is_moe and det.confidence >= 0.8


def test_detect_from_metadata_moe_qwen4():
    md = {"general.architecture": "qwen4moe", "qwen4moe.expert_count": 4,
          "qwen4moe.expert_used_count": 2}
    det = detect_architecture(md, MOE_NAMES)
    assert det.architecture == "qwen4moe" and det.is_moe
    assert any("MoE" in e for e in det.evidence)


def test_detect_heuristic_moe_without_metadata():
    det = detect_architecture({}, MOE_NAMES)
    assert det.is_moe and det.architecture != "unknown"
    assert det.source == "tensor-heuristics"
    assert det.confidence >= 0.6


def test_detect_heuristic_qwen_biases():
    names = [n.replace("blk.0.attn_q.weight", "blk.0.attn_q.weight")
             for n in DENSE_NAMES] + ["blk.0.attn_q.bias", "blk.0.attn_k.bias"]
    det = detect_architecture({}, names)
    assert det.has_qkv_bias and det.architecture == "qwen2"


def test_detect_heuristic_mla_deepseek():
    names = DENSE_NAMES + ["blk.0.attn_q_a.weight", "blk.0.attn_kv_a_mqa.weight"]
    det = detect_architecture({}, names)
    assert det.is_mla and det.architecture == "deepseek"


def test_detect_unknown_empty():
    det = detect_architecture({}, [])
    assert det.architecture == "unknown" and det.confidence <= 0.3
    det2 = detect_architecture(None, None)
    assert det2.architecture == "unknown"


def test_unrecognized_metadata_falls_back():
    det = detect_architecture({"general.architecture": "weirdarch"}, MOE_NAMES)
    assert det.architecture != "unknown" and det.is_moe
    assert det.raw_architecture == "weirdarch"


def test_infer_config_from_metadata():
    md = {"general.architecture": "qwen4moe", "qwen4moe.block_count": 2,
          "qwen4moe.embedding_length": 32, "qwen4moe.feed_forward_length": 48,
          "qwen4moe.attention.head_count": 4, "qwen4moe.attention.head_count_kv": 2,
          "qwen4moe.context_length": 512, "qwen4moe.rope.freq_base": 10000.0,
          "qwen4moe.expert_count": 4, "qwen4moe.expert_used_count": 2}
    cfg = infer_config(md, MOE_NAMES)
    assert cfg.n_layers == 2 and cfg.hidden == 32 and cfg.intermediate == 48
    assert cfg.n_heads == 4 and cfg.n_kv_heads == 2
    assert cfg.context_length == 512 and cfg.rope_theta == 10000.0
    assert cfg.n_experts == 4 and cfg.top_k == 2


def test_infer_config_layers_from_names_fallback():
    cfg = infer_config({}, DENSE_NAMES)
    assert cfg.n_layers == 2   # counted from blk.0/blk.1 prefixes


class _FakeTensor:
    def __init__(self, name):
        self.name = name


class _FakeParsed:
    metadata = {"general.architecture": "gemma4", "gemma4.block_count": 1,
                "gemma4.embedding_length": 32, "gemma4.expert_count": 4}
    tensors = [_FakeTensor(n) for n in MOE_NAMES]


def test_detect_from_reader_like_object():
    det, cfg = detect_from_reader(_FakeParsed())
    assert det.architecture == "gemma4" and cfg.hidden == 32
    assert cfg.n_experts == 4


def test_map_tensor_names_roles():
    roles = map_tensor_names(DENSE_NAMES, "llama")
    assert roles["token_embd.weight"] == "embed_tokens"
    assert roles["blk.0.attn_q.weight"] == "layers.0.self_attn.q_proj"
    assert roles["blk.0.ffn_gate.weight"] == "layers.0.mlp.gate_proj"
    assert roles["output.weight"] == "lm_head"
    mapper = WeightNameMapper("llama", DENSE_NAMES)
    by_layer = mapper.by_layer()
    assert by_layer[0]["blk.0.attn_norm.weight"] == "layers.0.input_layernorm"
    assert "global" in by_layer
    grouped = mapper.grouped_roles()
    total_gate = sum(len(v) for k, v in grouped.items() if k.endswith("mlp.gate_proj"))
    assert total_gate == 2


def test_mapper_unknown_names():
    mapper = WeightNameMapper("llama", DENSE_NAMES + ["mystery_tensor.weight"])
    assert mapper.unknown() == ["mystery_tensor.weight"]
    assert not mapper.is_known("mystery_tensor.weight")


def test_validate_completeness_ok_dense():
    rep = validate_completeness({"general.architecture": "llama"}, DENSE_NAMES)
    assert rep.ok and rep.missing == [] and rep.present_layers == [0, 1]
    assert rep.n_tensors == len(DENSE_NAMES)


def test_validate_completeness_missing_tensors():
    broken = [n for n in DENSE_NAMES if n != "blk.1.ffn_down.weight"]
    rep = validate_completeness({"general.architecture": "llama"}, broken)
    assert not rep.ok and "blk.1.ffn_down.weight" in rep.missing


def test_validate_completeness_moe_ok_and_missing_router():
    md = {"general.architecture": "qwen4moe"}
    rep = validate_completeness(md, MOE_NAMES)
    assert rep.ok, rep.missing
    broken = [n for n in MOE_NAMES if "ffn_gate_inp" not in n]
    rep2 = validate_completeness(md, broken)
    assert not rep2.ok and any("ffn_gate_inp" in m for m in rep2.missing)


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-095 PASS: arch mapper ({len(tests)} tests) - "
          "universal auto-detect")
    print("SILICON095_ARCH_MAPPER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
