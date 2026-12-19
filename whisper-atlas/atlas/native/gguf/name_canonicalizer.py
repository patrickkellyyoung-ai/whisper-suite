"""GGUF tensor name canonicalizer across HF / Llama / Qwen / Gemma (ATLAS3-038-R2).

Different exporters spell the same weight differently::

    HF:    model.layers.12.self_attn.q_proj.weight
    GGUF:  blk.12.attn_q.weight

``canonicalize_name`` rewrites source names into the GGUF namespace used by
``arch_mapper`` (``blk.<layer>.<role>.<weight|bias>`` plus the globals
``token_embd``, ``output``, ``output_norm`` and ``rope_freqs``).

Supported sources:
  * HuggingFace Llama / Qwen2 / Qwen3 / Gemma / Gemma2 safetensors names
    (``model.layers.N.*`` with an optional ``model.`` or ``transformer.`` prefix).
  * Qwen MoE router/shared-expert/per-expert tensors.
  * Gemma2 extra post-attention and post-FFW norms.
  * Already-canonical GGUF names, which are returned unchanged (idempotent).

``canonicalize_state_dict`` rewrites an entire mapping and refuses collisions
so two different source tensors can never silently overwrite each other.
``detect_format`` reports whether a tensor list looks GGUF, HF or unknown.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, Mapping, Optional, Tuple, TypeVar

TOKEN = "ATLAS3-038-R2_OK"

T = TypeVar("T")

# Canonical GGUF roles (mirrors apex-style loader roles in arch_mapper).
GLOBAL_NAMES = {
    "embed_tokens.weight": "token_embd.weight",
    "embed_tokens.bias": "token_embd.bias",
    "norm.weight": "output_norm.weight",
    "norm.bias": "output_norm.bias",
    "lm_head.weight": "output.weight",
    "lm_head.bias": "output.bias",
    "rotary_emb.inv_freq": "rope_freqs.weight",
}

HF_ROLE_MAP: Dict[str, str] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "self_attn.rotary_emb": "rope_freqs",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "mlp.gate_up_proj": "ffn_gate_up_exps",
    "mlp.gate": "ffn_gate_inp",            # MoE router
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
    "mlp.shared_expert_gate": "ffn_gate_inp_shexp",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "pre_feedforward_layernorm": "post_attention_norm",   # Gemma2
    "post_feedforward_layernorm": "post_ffw_norm",        # Gemma2
    "attn_norm": "attn_norm",
    "ffn_norm": "ffn_norm",
}

EXPERT_ROLE_MAP = {
    "gate_proj": "ffn_gate_exps",
    "up_proj": "ffn_up_exps",
    "down_proj": "ffn_down_exps",
    "gate_up_proj": "ffn_gate_up_exps",
}

CANONICAL_GLOBAL_ROLES = {"token_embd", "output", "output_norm", "rope_freqs"}
CANONICAL_LAYER_ROLES = set(HF_ROLE_MAP.values()) | {
    "attn_q_norm", "attn_k_norm", "ffn_gate_inp_shexp",
    "post_attention_norm", "post_ffw_norm",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
}

_LAYER_RE = re.compile(r"^(?:model\.|transformer\.)?layers\.(\d+)\.(.+)$")
_EXPERT_RE = re.compile(r"^mlp\.experts\.(\d+)\.(.+)$")
_CANON_LAYER_RE = re.compile(
    r"^blk\.(\d+)\.([a-z0-9_]+)(?:\.expert(\d+))?\.(weight|bias)$")
_CANON_GLOBAL_RE = re.compile(r"^(token_embd|output|output_norm|rope_freqs)\.(weight|bias)$")


class CanonicalizeError(ValueError):
    """Unrecognised tensor name or ambiguous mapping."""


class CanonicalizationConflict(CanonicalizeError):
    """Two distinct source names resolve to the same canonical name."""


def _split_dtype_suffix(rest: str) -> Tuple[str, str]:
    """Return ``(base, suffix)`` where suffix is '.weight' / '.bias'."""
    for suffix in (".weight", ".bias"):
        if rest.endswith(suffix):
            return rest[: -len(suffix)], suffix
    raise CanonicalizeError(f"tensor name has no .weight/.bias suffix: {rest!r}")


def is_canonical(name: str) -> bool:
    """True when ``name`` is already in the GGUF canonical namespace."""
    if _CANON_GLOBAL_RE.match(name):
        return True
    m = _CANON_LAYER_RE.match(name)
    return bool(m and m.group(2) in CANONICAL_LAYER_ROLES)


def _strip_optional_prefix(name: str) -> str:
    for prefix in ("model.", "transformer."):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _canonicalize_hf(name: str) -> str:
    stripped = _strip_optional_prefix(name)
    if stripped in GLOBAL_NAMES:
        return GLOBAL_NAMES[stripped]

    m = _LAYER_RE.match(name)
    if not m:
        raise CanonicalizeError(f"unrecognised tensor name: {name!r}")
    layer, rest = m.group(1), m.group(2)

    # Per-expert MoE tensors: mlp.experts.E.gate_proj.weight
    em = _EXPERT_RE.match(rest)
    if em:
        expert_idx, inner = em.group(1), em.group(2)
        base, suffix = _split_dtype_suffix(inner)
        role = EXPERT_ROLE_MAP.get(base)
        if role is None:
            raise CanonicalizeError(f"unknown MoE expert projection: {name!r}")
        return f"blk.{layer}.{role}.expert{expert_idx}{suffix}"

    if rest == "self_attn.rotary_emb.inv_freq":
        return f"blk.{layer}.rope_freqs.weight"

    base, suffix = _split_dtype_suffix(rest)
    role = HF_ROLE_MAP.get(base)
    if role is None:
        raise CanonicalizeError(f"unknown HuggingFace tensor suffix: {name!r}")
    if base == "self_attn.rotary_emb":
        return f"blk.{layer}.rope_freqs{suffix}"
    return f"blk.{layer}.{role}{suffix}"


def canonicalize_name(name: str, *, strict: bool = True) -> str:
    """Map one source tensor name into canonical GGUF form.

    Already-canonical GGUF names pass through unchanged, making the function
    idempotent.  With ``strict=False`` unknown names are returned with only
    whitespace trimmed instead of raising.
    """
    if not isinstance(name, str) or not name.strip():
        raise CanonicalizeError("tensor name must be a non-empty string")
    name = name.strip()
    if is_canonical(name):
        return name
    if _CANON_LAYER_RE.match(name):
        # blk.N.<role>.weight with an unknown role: reject in strict mode.
        m = _CANON_LAYER_RE.match(name)
        if m and m.group(2) in CANONICAL_LAYER_ROLES:
            return name
        if strict:
            raise CanonicalizeError(f"unknown canonical layer role: {name!r}")
        return name
    try:
        return _canonicalize_hf(name)
    except CanonicalizeError:
        if strict:
            raise
        return name


def canonicalize_names(names: Iterable[str], *, strict: bool = True) -> Dict[str, str]:
    """Map every source name to canonical form (collision-safe)."""
    mapping: Dict[str, str] = {}
    sources: Dict[str, str] = {}
    for source in names:
        canonical = canonicalize_name(source, strict=strict)
        if canonical in sources and sources[canonical] != source:
            raise CanonicalizationConflict(
                f"{sources[canonical]!r} and {source!r} both map to {canonical!r}")
        sources[canonical] = source
        mapping[source] = canonical
    return mapping


def canonicalize_state_dict(state: Mapping[str, T], *, strict: bool = True) -> Dict[str, T]:
    """Return a new dict keyed by canonical tensor names."""
    mapping = canonicalize_names(state.keys(), strict=strict)
    out: Dict[str, T] = {}
    for source, value in state.items():
        canonical = mapping[source]
        if canonical in out:
            raise CanonicalizationConflict(
                f"duplicate canonical tensor {canonical!r}")
        out[canonical] = value
    return out


def detect_format(names: Iterable[str]) -> str:
    """Classify a tensor list as ``gguf``, ``hf`` or ``unknown``."""
    names = [n for n in names if isinstance(n, str)]
    if not names:
        return "unknown"
    canonical = sum(1 for n in names if is_canonical(n))
    if canonical == len(names):
        return "gguf"
    hf_markers = ("model.layers.", "transformer.layers.", "layers.",
                  "model.embed_tokens.", "lm_head.", "self_attn.", "mlp.")
    hf_like = sum(1 for n in names if any(m in n for m in hf_markers))
    if hf_like and canonical == 0:
        return "hf"
    return "unknown"


def main() -> int:
    assert canonicalize_name("model.layers.0.self_attn.q_proj.weight") == "blk.0.attn_q.weight"
    assert canonicalize_name("model.layers.3.mlp.down_proj.weight") == "blk.3.ffn_down.weight"
    assert canonicalize_name("blk.7.attn_q.weight") == "blk.7.attn_q.weight"
    assert canonicalize_name("model.layers.1.pre_feedforward_layernorm.weight") == \
        "blk.1.post_attention_norm.weight"
    sd = canonicalize_state_dict({
        "model.embed_tokens.weight": 1,
        "lm_head.weight": 2,
        "model.layers.0.self_attn.k_proj.weight": 3,
    })
    assert sd == {"token_embd.weight": 1, "output.weight": 2, "blk.0.attn_k.weight": 3}
    assert detect_format(sd.keys()) == "gguf"
    print(TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
