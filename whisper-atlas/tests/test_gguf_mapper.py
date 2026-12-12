# ATLAS-381: universal GGUF-to-logical tensor name mapper tests.
#
# Acceptance: resolves all tensors across Llama, Qwen2/3, Gemma4,
# DeepSeek2, Mistral3 naming - in both llama.cpp GGUF dialect
# (blk.{i}.*) and HF dialect (model.layers.{i}.*) used by this repo's
# golden fixtures, cross-checked against the real golden GGUF tensor
# inventory via GgufTensorSource.
#
# Run: python tests/test_gguf_mapper.py
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.arch.gguf_mapper import GgufNameMapper, parse_tensor_name  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"


def llama_gguf_names(layers=2):
    names = ["token_embd.weight", "output_norm.weight", "output.weight"]
    for i in range(layers):
        for suffix in ("attn_norm.weight", "attn_q.weight", "attn_k.weight",
                       "attn_v.weight", "attn_output.weight", "ffn_norm.weight",
                       "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"):
            names.append(f"blk.{i}.{suffix}")
    return names


def llama_hf_names(layers=2):
    names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(layers):
        for suffix in ("input_layernorm.weight", "self_attn.q_proj.weight",
                       "self_attn.k_proj.weight", "self_attn.v_proj.weight",
                       "self_attn.o_proj.weight", "post_attention_layernorm.weight",
                       "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            names.append(f"model.layers.{i}.{suffix}")
    return names


# --------------------------------------------------------------------------
def test_llama_gguf_and_hf_dialects_unify():
    mapper = GgufNameMapper("llama")
    gguf_roles = mapper.map_all(llama_gguf_names())
    hf_roles = GgufNameMapper("llama").map_all(llama_hf_names())
    assert set(gguf_roles) == set(hf_roles), (set(gguf_roles) ^ set(hf_roles))
    assert "layers.1.self_attn.q_proj" in gguf_roles
    assert "layers.0.mlp.down_proj" in gguf_roles
    assert gguf_roles["embed_tokens"] == "token_embd.weight"
    assert gguf_roles["final_norm"] == "output_norm.weight"
    assert gguf_roles["lm_head"] == "output.weight"
    assert gguf_roles["layers.1.post_attention_layernorm"] == "blk.1.ffn_norm.weight"
    m = parse_tensor_name("blk.7.attn_q.weight", "llama")
    assert (m.role, m.layer, m.kind, m.known) == ("layers.7.self_attn.q_proj", 7, "layer", True)


def test_golden_fixture_inventory_all_known():
    with GgufTensorSource(FIXTURE / "model_f32.gguf") as src:
        raw_names = [t.name for t in src.list_tensors()]
    mapper = GgufNameMapper("llama")
    roles = mapper.map_all(raw_names)
    assert mapper.all_known(), mapper.unknown_names()
    assert len(roles) == 21
    assert roles["embed_tokens"] == "model.embed_tokens.weight"
    assert roles["final_norm"] == "model.norm.weight"
    assert roles["lm_head"] == "lm_head.weight"
    assert roles["layers.1.mlp.gate_proj"] == "model.layers.1.mlp.gate_proj.weight"


# --------------------------------------------------------------------------
def test_qwen_and_gemma_qk_norms_and_biases():
    qwen_gguf = [
        "blk.0.attn_norm.weight", "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight",
        "blk.0.attn_q.weight", "blk.0.attn_q.bias", "blk.0.attn_v.bias",
        "blk.0.ffn_norm.weight", "token_embd.weight", "output_norm.weight", "output.weight",
    ]
    mapper = GgufNameMapper("qwen2")
    roles = mapper.map_all(qwen_gguf)
    assert roles["layers.0.self_attn.q_norm"] == "blk.0.attn_q_norm.weight"
    assert roles["layers.0.self_attn.k_norm"] == "blk.0.attn_k_norm.weight"
    assert roles["layers.0.self_attn.q_proj.bias"] == "blk.0.attn_q.bias"
    assert roles["layers.0.self_attn.v_proj.bias"] == "blk.0.attn_v.bias"
    assert mapper.all_known()

    gemma = GgufNameMapper("gemma4")
    m = gemma.map("blk.3.post_attention_norm.weight")
    assert m.role == "layers.3.post_attention_layernorm"
    m = gemma.map("blk.3.attn_q_norm.weight")
    assert m.role == "layers.3.self_attn.q_norm"


# --------------------------------------------------------------------------
def test_deepseek_mla_and_moe_experts():
    names = [
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_a.weight", "blk.0.attn_q_b.weight",
        "blk.0.attn_kv_a_mqa.weight", "blk.0.attn_kv_b.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_norm.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight", "blk.0.ffn_down_shexp.weight",
    ]
    mapper = GgufNameMapper("deepseek2")
    roles = mapper.map_all(names)
    assert roles["layers.0.self_attn.q_a_proj"] == "blk.0.attn_q_a.weight"
    assert roles["layers.0.self_attn.kv_a_mqa_proj"] == "blk.0.attn_kv_a_mqa.weight"
    assert roles["layers.0.mlp.router_gate"] == "blk.0.ffn_gate_inp.weight"
    assert roles["layers.0.experts.gate_proj"] == "blk.0.ffn_gate_exps.weight"
    assert roles["layers.0.shared_expert.down_proj"] == "blk.0.ffn_down_shexp.weight"
    assert mapper.all_known()

    # Per-expert file naming carries the expert index into the role.
    m = parse_tensor_name("blk.2.ffn_gate_exps.5.weight", "deepseek2")
    assert m.role == "layers.2.experts.5.gate_proj" and m.expert == 5


# --------------------------------------------------------------------------
def test_mistral_unknown_and_duplicates():
    mapper = GgufNameMapper("mistral3")
    assert mapper.known_architecture
    m = mapper.map("blk.0.attn_q_norm.weight")
    assert m.role == "layers.0.self_attn.q_norm"

    unknown = parse_tensor_name("blk.0.some_future_thing.weight", "llama")
    assert not unknown.known and unknown.role.startswith("unknown:")
    assert unknown.layer == 0 and unknown.kind == "unknown"
    assert parse_tensor_name("totally_made_up").known is False

    # Duplicate logical roles are an explicit error, never a silent overwrite.
    dup = GgufNameMapper("llama")
    try:
        dup.map_all(["blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"])
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate logical role silently accepted")

    # Unknown architecture still suffix-maps (universal naming), flagged.
    odd = GgufNameMapper("some-future-arch")
    assert not odd.known_architecture
    assert odd.map("blk.0.attn_q.weight").known


test_llama_gguf_and_hf_dialects_unify()
test_golden_fixture_inventory_all_known()
test_qwen_and_gemma_qk_norms_and_biases()
test_deepseek_mla_and_moe_experts()
test_mistral_unknown_and_duplicates()

print("ATLAS-381 PASS: GGUF names map to logical roles across Llama/Qwen2/3/Gemma4/DeepSeek2/Mistral3 + HF dialect")
print("ATLAS381_GGUF_MAPPER_OK")
