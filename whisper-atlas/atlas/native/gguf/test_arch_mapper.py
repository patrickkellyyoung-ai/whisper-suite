"""Tests for GGUF architecture auto-mapper (ATLAS3-004)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arch_mapper import (  # noqa: E402
    ArchMappingError,
    ArchitectureMapper,
    FAMILY_DEEPSEEK2,
    FAMILY_GEMMA,
    FAMILY_GEMMA2,
    FAMILY_LLAMA,
    FAMILY_MISTRAL,
    FAMILY_MIXTRAL,
    FAMILY_PHI3,
    FAMILY_QWEN2,
    FAMILY_QWEN2_MOE,
    FAMILY_QWEN3,
    FAMILY_QWEN3_MOE,
    ROLE_ATTN_K_NORM,
    ROLE_ATTN_Q,
    ROLE_ATTN_Q_NORM,
    ROLE_FFN_GATE_EXPS,
    ROLE_OUTPUT,
    ROLE_TOKEN_EMBD,
    classify_tensor,
    infer_family,
    map_architecture,
    map_tensors,
    supported_architectures,
)


def _meta(arch="llama", **overrides):
    base = {
        "general.architecture": arch,
        "general.name": f"{arch}-test",
        f"{arch}.block_count": 2,
        f"{arch}.context_length": 4096,
        f"{arch}.embedding_length": 256,
        f"{arch}.feed_forward_length": 512,
        f"{arch}.attention.head_count": 4,
        f"{arch}.attention.head_count_kv": 2,
        f"{arch}.rope.freq_base": 10000.0,
        f"{arch}.rope.dimension_count": 64,
        f"{arch}.attention.layer_norm_rms_epsilon": 1e-5,
        "tokenizer.ggml.tokens": ["a", "b", "c", "d"],
    }
    for key, value in overrides.items():
        dotted = key.replace("__", ".")
        base[f"{arch}.{dotted}" if not dotted.startswith(("general.", "tokenizer.")) else dotted] = value
    return base


def test_maps_all_supported_families():
    for arch_str, family in [
        ("llama", FAMILY_LLAMA), ("qwen2", FAMILY_QWEN2), ("qwen3", FAMILY_QWEN3),
        ("gemma", FAMILY_GEMMA), ("gemma2", FAMILY_GEMMA2), ("mistral", FAMILY_MISTRAL),
        ("qwen2moe", FAMILY_QWEN2_MOE), ("qwen3_moe", FAMILY_QWEN3_MOE),
        ("deepseek2", FAMILY_DEEPSEEK2),
    ]:
        extra = {"expert_count": 4, "expert_used_count": 2} if "moe" in arch_str or arch_str == "deepseek2" else {}
        m = _meta(arch_str, **extra)
        arch = map_architecture(m)
        assert arch.family == family
        assert arch.n_layers == 2 and arch.n_embd == 256 and arch.n_ff == 512
        assert arch.n_head == 4 and arch.n_head_kv == 2
        assert arch.head_dim == 64 and arch.kv_dim == 128 and arch.attn_q_dim == 256
        assert arch.rope.dim == 64 and arch.rope.freq_base == 10000.0
        assert arch.vocab_size == 4 and arch.context_length == 4096
        assert arch.display_name == f"{arch_str}-test"
        assert arch.as_dict()["kv_dim"] == 128


def test_mixtral_moe_mapping_and_validation():
    m = _meta("mixtral", expert_count=8, expert_used_count=2,
              expert_feed_forward_length=1024)
    arch = map_architecture(m)
    assert arch.family == FAMILY_MIXTRAL and arch.is_moe
    assert arch.moe.expert_count == 8 and arch.moe.expert_used_count == 2
    assert arch.moe.expert_feed_forward_length == 1024
    assert arch.as_dict()["moe"]["expert_used_count"] == 2

    bad = _meta("mixtral", expert_count=4, expert_used_count=6)
    try:
        map_architecture(bad)
        raise AssertionError("expected expert_used>expert_count error")
    except ArchMappingError as exc:
        assert exc.code == "bad_field"


def test_head_dim_and_rope_errors():
    try:
        map_architecture(_meta("llama", embedding_length=250))
        raise AssertionError("expected non-divisible embedding error")
    except ArchMappingError as exc:
        assert exc.code == "embedding_not_divisible"

    try:
        map_architecture(_meta("llama", attention__head_count_kv=8))
        raise AssertionError("expected kv heads > heads error")
    except ArchMappingError as exc:
        assert exc.code == "head_mismatch"

    try:
        map_architecture(_meta("llama", rope__dimension_count=63))
        raise AssertionError("expected odd rope dim error")
    except ArchMappingError as exc:
        assert exc.code == "rope_dim"

    try:
        map_architecture(_meta("llama", rope__dimension_count=128))
        raise AssertionError("expected rope dim > head_dim error")
    except ArchMappingError as exc:
        assert exc.code == "rope_dim"

    try:
        map_architecture(_meta("llama", attention__key_length=64,
                               attention__value_length=32))
        raise AssertionError("expected value/key head dim mismatch")
    except ArchMappingError as exc:
        assert exc.code == "head_dim_mismatch"


def test_explicit_key_length_and_rope_scaling():
    m = _meta("llama", attention__key_length=128, rope__scaling__type="linear",
              rope__scaling__factor=2.0)
    arch = map_architecture(m)
    assert arch.head_dim == 128 and arch.attn_q_dim == 512
    assert arch.rope.scaling_type == "linear" and arch.rope.scaling_factor == 2.0

    m2 = _meta("llama", rope__scaling__type=2, rope__scaling__factor=4.0)
    arch2 = map_architecture(m2)
    assert arch2.rope.scaling_type == "yarn" and arch2.rope.scaling_factor == 4.0


def test_unknown_and_missing_architecture():
    try:
        map_architecture({"general.architecture": "frobnicate"})
        raise AssertionError("expected unknown arch error")
    except ArchMappingError as exc:
        assert exc.code == "unknown_architecture"
        assert "frobnicate" in exc.message

    try:
        map_architecture({})
        raise AssertionError("expected missing arch error")
    except ArchMappingError as exc:
        assert exc.code == "missing_architecture"

    assert infer_family(["token_embd.weight", "output_norm.weight",
                         "blk.0.attn_q_norm.weight"]) == FAMILY_QWEN3
    assert infer_family(["token_embd.weight", "blk.0.ffn_gate_inp.weight"]) == FAMILY_MIXTRAL
    assert infer_family([]) is None


def test_infer_family_from_tensors_when_meta_omits_arch():
    meta = {k: v for k, v in _meta("qwen3").items() if k != "general.architecture"}
    names = [
        "token_embd.weight", "output_norm.weight", "output.weight",
        "blk.0.attn_norm.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
        "blk.0.attn_v.weight", "blk.0.attn_output.weight",
        "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight",
        "blk.0.ffn_norm.weight", "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
        "blk.1.attn_norm.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight",
        "blk.1.attn_v.weight", "blk.1.attn_output.weight",
        "blk.1.ffn_norm.weight", "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight", "blk.1.ffn_down.weight",
    ]
    arch = map_architecture(meta, names)
    assert arch.family == FAMILY_QWEN3
    assert arch.tied_output is False  # output.weight tensor present
    bindings = map_tensors(arch, names)
    roles = {b.role for b in bindings}
    assert ROLE_TOKEN_EMBD in roles and ROLE_ATTN_Q_NORM in roles
    assert ROLE_ATTN_K_NORM in roles and ROLE_OUTPUT in roles


def test_tensor_classification_roles_and_layers():
    arch = map_architecture(_meta("llama"))
    assert classify_tensor("token_embd.weight", arch).role == ROLE_TOKEN_EMBD
    q = classify_tensor("blk.1.attn_q.weight", arch)
    assert q.role == ROLE_ATTN_Q and q.layer == 1
    assert classify_tensor("blk.0.something_unknown.weight", arch) is None
    assert classify_tensor("not_a_tensor", arch) is None
    try:
        classify_tensor("blk.5.attn_q.weight", arch)
        raise AssertionError("expected layer out of range")
    except ArchMappingError as exc:
        assert exc.code == "layer_out_of_range"


def test_map_tensors_requires_core_layers():
    arch = map_architecture(_meta("llama"))
    complete = []
    for layer in range(2):
        complete += [
            f"blk.{layer}.attn_norm.weight", f"blk.{layer}.attn_q.weight",
            f"blk.{layer}.attn_output.weight", f"blk.{layer}.ffn_norm.weight",
        ]
    bindings = map_tensors(arch, complete + ["token_embd.weight"])
    assert len(bindings) == 9
    assert all(b.layer in (0, 1) for b in bindings if b.role != ROLE_TOKEN_EMBD)

    missing = [n for n in complete if n != "blk.1.ffn_norm.weight"]
    try:
        map_tensors(arch, missing)
        raise AssertionError("expected missing tensor error")
    except ArchMappingError as exc:
        assert exc.code == "missing_tensors"
        assert "layer 1" in exc.message

    try:
        map_tensors(arch, ["mystery.weight"])
        raise AssertionError("expected no_layers error")
    except ArchMappingError as exc:
        assert exc.code == "no_layers"


def test_tied_output_and_mapper_state():
    arch = map_architecture(_meta("gemma2"))
    assert arch.family == FAMILY_GEMMA2 and arch.tied_output is True

    mapper = ArchitectureMapper()
    names = []
    for layer in range(2):
        names += [
            f"blk.{layer}.attn_norm.weight", f"blk.{layer}.attn_q.weight",
            f"blk.{layer}.attn_output.weight", f"blk.{layer}.ffn_norm.weight",
        ]
    names += ["token_embd.weight", "output.weight"]
    loaded = mapper.load(_meta("llama"), names)
    assert loaded.family == FAMILY_LLAMA and loaded.tied_output is False
    assert mapper.architecture is loaded
    assert len(mapper.bindings) == 10
    roles = mapper.roles()
    assert len(roles[ROLE_ATTN_Q]) == 2
    layer0 = mapper.layer_bindings(0)
    assert layer0[ROLE_ATTN_Q].name == "blk.0.attn_q.weight"


def test_moe_expert_tensor_roles_and_phi3():
    arch = map_architecture(_meta("mixtral", expert_count=8, expert_used_count=2,
                                  expert_feed_forward_length=512))
    assert classify_tensor("blk.0.ffn_gate_exps.weight", arch).role == ROLE_FFN_GATE_EXPS

    phi = map_architecture(_meta("phi3"))
    assert phi.family == FAMILY_PHI3
    assert classify_tensor("blk.0.attn_qkv.weight", phi) is None  # fused name not mapped


def test_supported_architectures_listing_and_kv_forms():
    sup = supported_architectures()
    for name in ("llama", "qwen2", "qwen3", "gemma", "mistral", "mixtral", "qwen2moe"):
        assert name in sup
    # Accept (key, value) pair iterables
    arch = map_architecture(list(_meta("llama").items()))
    assert arch.family == FAMILY_LLAMA
    # GTUFHeader-like wrapper
    class Header:
        class metadata:
            raw = _meta("qwen2")
    assert map_architecture(Header()).family == FAMILY_QWEN2
