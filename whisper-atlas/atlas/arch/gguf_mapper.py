"""ATLAS-381: universal GGUF-to-logical tensor name mapper.

GGUF files name tensors in llama.cpp convention (``token_embd.weight``,
``blk.{i}.attn_q.weight``, ``blk.{i}.ffn_gate_exps.weight`` ...), while
HF-style checkpoints (including this repo's golden fixtures) use
``model.embed_tokens.weight`` / ``model.layers.{i}.self_attn.q_proj.weight``.
This module maps both dialects - across Llama, Qwen2/3, Gemma4,
DeepSeek2 (incl. MLA + MoE shared/routed experts) and Mistral3 - to one
canonical logical role vocabulary:

    embed_tokens, final_norm, lm_head,
    layers.{i}.input_layernorm, layers.{i}.self_attn.{q,k,v,o}_proj,
    layers.{i}.self_attn.q_norm / k_norm, layers.{i}.post_attention_layernorm,
    layers.{i}.mlp.{gate,up,down}_proj, layers.{i}.mlp.router_gate,
    layers.{i}.experts.{gate,up,down}_proj (stacked) or
    layers.{i}.experts.{e}.{gate,up,down}_proj (per-expert files),
    layers.{i}.shared_expert.{gate,up,down}_proj, MLA q_a/q_b/kv_a/kv_b ...

Parsing is suffix-driven after stripping the layer prefix, so new
architectures that reuse llama.cpp naming map correctly without code
changes. Unrecognized names never crash: they map to role
``unknown:<raw>`` with ``known=False`` and the raw name preserved.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Layer prefixes in either dialect.
_LAYER_PREFIXES = [
    re.compile(r"^blk\.(\d+)\."),               # llama.cpp GGUF
    re.compile(r"^model\.layers\.(\d+)\."),     # HF-style (golden fixtures)
    re.compile(r"^layers\.(\d+)\."),            # already-canonical
]

# Global (non-layer) suffix -> logical role.
_GLOBAL_SUFFIXES: dict[str, str] = {
    "token_embd.weight": "embed_tokens",
    "model.embed_tokens.weight": "embed_tokens",
    "embed_tokens.weight": "embed_tokens",
    "output_norm.weight": "final_norm",
    "model.norm.weight": "final_norm",
    "norm.weight": "final_norm",
    "output.weight": "lm_head",
    "lm_head.weight": "lm_head",
    "model.lm_head.weight": "lm_head",
}

# Per-layer suffix -> logical suffix (appended to layers.{i}.).
_LAYER_SUFFIXES: dict[str, str] = {
    # norms
    "attn_norm.weight": "input_layernorm",
    "input_layernorm.weight": "input_layernorm",
    "ffn_norm.weight": "post_attention_layernorm",
    "post_attention_layernorm.weight": "post_attention_layernorm",
    "post_attention_norm.weight": "post_attention_layernorm",
    "pre_feedforward_norm.weight": "pre_feedforward_layernorm",
    "post_feedforward_norm.weight": "post_feedforward_layernorm",
    # attention projections
    "attn_q.weight": "self_attn.q_proj",
    "attn_k.weight": "self_attn.k_proj",
    "attn_v.weight": "self_attn.v_proj",
    "attn_output.weight": "self_attn.o_proj",
    "self_attn.q_proj.weight": "self_attn.q_proj",
    "self_attn.k_proj.weight": "self_attn.k_proj",
    "self_attn.v_proj.weight": "self_attn.v_proj",
    "self_attn.o_proj.weight": "self_attn.o_proj",
    # per-head QK norms (Qwen3, Gemma, Mistral3 GGUF variants)
    "attn_q_norm.weight": "self_attn.q_norm",
    "attn_k_norm.weight": "self_attn.k_norm",
    "q_norm.weight": "self_attn.q_norm",
    "k_norm.weight": "self_attn.k_norm",
    "self_attn.q_norm.weight": "self_attn.q_norm",
    "self_attn.k_norm.weight": "self_attn.k_norm",
    # dense FFN
    "ffn_gate.weight": "mlp.gate_proj",
    "ffn_up.weight": "mlp.up_proj",
    "ffn_down.weight": "mlp.down_proj",
    "mlp.gate_proj.weight": "mlp.gate_proj",
    "mlp.up_proj.weight": "mlp.up_proj",
    "mlp.down_proj.weight": "mlp.down_proj",
    # MoE router + stacked/per-expert routed experts
    "ffn_gate_inp.weight": "mlp.router_gate",
    "ffn_gate_exps.weight": "experts.gate_proj",
    "ffn_up_exps.weight": "experts.up_proj",
    "ffn_down_exps.weight": "experts.down_proj",
    # MoE shared expert (DeepSeek-style shexp naming)
    "ffn_gate_shexp.weight": "shared_expert.gate_proj",
    "ffn_up_shexp.weight": "shared_expert.up_proj",
    "ffn_down_shexp.weight": "shared_expert.down_proj",
    "shared_expert_gate.weight": "shared_expert.gate_proj",
    "shared_expert_up.weight": "shared_expert.up_proj",
    "shared_expert_down.weight": "shared_expert.down_proj",
    # DeepSeek MLA projections
    "attn_q_a.weight": "self_attn.q_a_proj",
    "attn_q_b.weight": "self_attn.q_b_proj",
    "attn_kv_a_mqa.weight": "self_attn.kv_a_mqa_proj",
    "attn_kv_b.weight": "self_attn.kv_b_proj",
    "attn_q_a_norm.weight": "self_attn.q_a_norm",
    "attn_kv_a_norm.weight": "self_attn.kv_a_norm",
}

KNOWN_ARCHITECTURES = frozenset({
    "llama", "qwen2", "qwen3", "qwen3.5", "gemma", "gemma4", "deepseek2",
    "deepseek-v2", "mistral", "mistral3",
})

_EXPERT_SUFFIX_RE = re.compile(r"^(ffn_(?:gate|up|down)_exps)\.(\d+)\.weight$")


@dataclass(frozen=True)
class MappedTensor:
    raw_name: str
    role: str
    layer: int | None
    kind: str  # embedding | final_norm | lm_head | layer | unknown
    expert: int | None = None
    is_bias: bool = False
    architecture: str | None = None

    @property
    def known(self) -> bool:
        return not self.role.startswith("unknown")

    def to_dict(self) -> dict:
        return {
            "raw_name": self.raw_name,
            "role": self.role,
            "layer": self.layer,
            "kind": self.kind,
            "expert": self.expert,
            "is_bias": self.is_bias,
            "architecture": self.architecture,
            "known": self.known,
        }


def _split_layer_prefix(name: str) -> tuple[int | None, str]:
    for pattern in _LAYER_PREFIXES:
        m = pattern.match(name)
        if m:
            return int(m.group(1)), name[m.end():]
    return None, name


def parse_tensor_name(raw_name: str, architecture: str | None = None) -> MappedTensor:
    """Map one GGUF/HF tensor name to its canonical logical role."""
    name = str(raw_name).strip()
    arch = architecture.strip().lower() if architecture else None

    is_bias = name.endswith(".bias")
    base = name[: -len(".bias")] + ".weight" if is_bias else name

    if base in _GLOBAL_SUFFIXES:
        role = _GLOBAL_SUFFIXES[base]
        kind = {"embed_tokens": "embedding", "final_norm": "final_norm",
                "lm_head": "lm_head"}[role]
        return MappedTensor(raw_name=name, role=role, layer=None, kind=kind,
                            is_bias=is_bias, architecture=arch)

    layer_idx, suffix = _split_layer_prefix(base)
    if layer_idx is not None:
        # Per-expert stacked variant: ffn_gate_exps.{e}.weight
        m = _EXPERT_SUFFIX_RE.match(suffix)
        if m:
            stem = {"ffn_gate_exps": "gate_proj", "ffn_up_exps": "up_proj",
                    "ffn_down_exps": "down_proj"}[m.group(1)]
            expert = int(m.group(2))
            return MappedTensor(
                raw_name=name, role=f"layers.{layer_idx}.experts.{expert}.{stem}",
                layer=layer_idx, kind="layer", expert=expert,
                is_bias=is_bias, architecture=arch)
        logical = _LAYER_SUFFIXES.get(suffix)
        if logical is not None:
            return MappedTensor(
                raw_name=name, role=f"layers.{layer_idx}.{logical}",
                layer=layer_idx, kind="layer", is_bias=is_bias, architecture=arch)
        # Bias variants of known projections (Qwen2 attn biases etc.):
        # suffix already normalized to .weight form above.
    return MappedTensor(raw_name=name, role=f"unknown:{name}", layer=layer_idx,
                        kind="unknown", is_bias=is_bias, architecture=arch)


class GgufNameMapper:
    """Stateful mapper for one model's tensor inventory."""

    def __init__(self, architecture: str | None = None):
        arch = architecture.strip().lower() if architecture else None
        self.architecture = arch
        # Unknown architectures still suffix-map (universal naming); the
        # flag is informational via known_architecture.
        self._mapped: dict[str, MappedTensor] = {}

    @property
    def known_architecture(self) -> bool:
        return self.architecture in KNOWN_ARCHITECTURES if self.architecture else False

    def map(self, raw_name: str) -> MappedTensor:
        mapped = parse_tensor_name(raw_name, self.architecture)
        self._mapped[raw_name] = mapped
        return mapped

    def map_all(self, raw_names) -> dict[str, str]:
        """Map an inventory to {logical_role: raw_name}.

        Raises ValueError when two raw names claim the same logical
        role (a corrupt or mismatched tensor table), listing both.
        """
        roles: dict[str, str] = {}
        for raw in raw_names:
            mapped = self.map(str(raw))
            role_key = mapped.role + (".bias" if mapped.is_bias else "")
            if role_key in roles:
                raise ValueError(
                    f"duplicate logical role {role_key!r}: "
                    f"{roles[role_key]!r} and {mapped.raw_name!r}")
            roles[role_key] = mapped.raw_name
        return roles

    def role_of(self, raw_name: str) -> str:
        return self.map(raw_name).role

    def is_known(self, raw_name: str) -> bool:
        return self.map(raw_name).known if hasattr(self, "_mapped") else parse_tensor_name(raw_name).known

    def unknown_names(self) -> list[str]:
        return [m.raw_name for m in self._mapped.values() if not m.known]

    def all_known(self) -> bool:
        return all(m.known for m in self._mapped.values())

    def __len__(self) -> int:
        return len(self._mapped)


__all__ = [
    "KNOWN_ARCHITECTURES",
    "GgufNameMapper",
    "MappedTensor",
    "parse_tensor_name",
]
