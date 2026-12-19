"""SILICON-095: Universal Architecture Auto-Detector & Weight Name Mapper.

Silicon-layer detector over GGUF metadata + tensor-name inventories:

* :func:`detect_architecture` - resolve arch string from
  ``general.architecture`` metadata, falling back to tensor-name
  heuristics (MoE stacks, MLA suffixes, shared experts, QK norms,
  bias presence) when metadata is absent/ambiguous. Returns a
  :class:`DetectedArchitecture` with normalized canonical arch,
  family (dense/moe/hybrid/mla flags), confidence + evidence trail.
* :func:`infer_config` - extract numeric config (layers, hidden,
  intermediate, heads, kv heads, ctx, rope theta, experts/top_k)
  from metadata, cross-checked against tensor inventories.
* :func:`map_tensor_names` / :class:`WeightNameMapper` - delegate
  role mapping to ``atlas.arch.gguf_mapper`` and group by layer/role.
* :func:`validate_completeness` - check required tensors per layer
  for the detected family; report missing/unexpected names.
* :func:`detect_from_reader` - convenience entry for a parsed
  ``GgufFile`` (SILICON-086) or plain (metadata, names) inputs.

Zero llama.cpp dependency.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from atlas.arch.gguf_mapper import GgufNameMapper, parse_tensor_name

__all__ = [
    "DetectedArchitecture", "InferredConfig", "CompletenessReport",
    "detect_architecture", "infer_config", "detect_from_reader",
    "map_tensor_names", "WeightNameMapper", "validate_completeness",
    "normalize_arch", "KNOWN_CANONICAL",
]

# metadata arch string -> canonical family name
_ARCH_ALIASES = {
    "llama": "llama", "llama2": "llama", "llama3": "llama",
    "mistral": "mistral", "mistral3": "mistral",
    "qwen2": "qwen2", "qwen": "qwen2", "qwen3": "qwen3",
    "qwen3.5": "qwen3.5", "qwen35": "qwen3.5",
    "qwen2moe": "qwen2moe", "qwen3moe": "qwen3moe",
    "qwen4moe": "qwen4moe", "qwen4": "qwen4moe",
    "gemma": "gemma", "gemma2": "gemma", "gemma3": "gemma",
    "gemma4": "gemma4", "gemma4moe": "gemma4",
    "deepseek2": "deepseek", "deepseek-v2": "deepseek",
    "deepseekv2": "deepseek", "deepseek": "deepseek",
    "deepseek3": "deepseek", "phi3": "phi", "phi4": "phi",
    "gpt2": "gpt2", "falcon": "falcon",
}
KNOWN_CANONICAL = frozenset(_ARCH_ALIASES.values())

_MOE_FAMILIES = {"qwen2moe", "qwen3moe", "qwen4moe", "gemma4", "deepseek"}
_HYBRID_HINTS = {"qwen3.5", "gemma4"}


def normalize_arch(raw: Optional[str]) -> Optional[str]:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    return _ARCH_ALIASES.get(key, key if key in KNOWN_CANONICAL else None)


@dataclass
class DetectedArchitecture:
    architecture: str            # canonical name or "unknown"
    raw_architecture: Optional[str]
    is_moe: bool = False
    is_hybrid: bool = False
    is_mla: bool = False
    has_qk_norm: bool = False
    has_qkv_bias: bool = False
    source: str = "metadata"     # metadata | tensor-heuristics | fallback
    confidence: float = 0.0
    evidence: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "architecture": self.architecture,
            "raw_architecture": self.raw_architecture,
            "is_moe": self.is_moe, "is_hybrid": self.is_hybrid,
            "is_mla": self.is_mla, "has_qk_norm": self.has_qk_norm,
            "has_qkv_bias": self.has_qkv_bias, "source": self.source,
            "confidence": self.confidence, "evidence": list(self.evidence),
        }


@dataclass
class InferredConfig:
    architecture: str
    n_layers: Optional[int] = None
    hidden: Optional[int] = None
    intermediate: Optional[int] = None
    n_heads: Optional[int] = None
    n_kv_heads: Optional[int] = None
    context_length: Optional[int] = None
    rope_theta: Optional[float] = None
    n_experts: Optional[int] = None
    top_k: Optional[int] = None
    vocab_size: Optional[int] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class CompletenessReport:
    architecture: str
    ok: bool
    missing: list = field(default_factory=list)
    present_layers: list = field(default_factory=list)
    unknown_names: list = field(default_factory=list)
    n_tensors: int = 0

    def to_dict(self) -> dict:
        return {"architecture": self.architecture, "ok": self.ok,
                "missing": list(self.missing),
                "present_layers": list(self.present_layers),
                "unknown_names": list(self.unknown_names),
                "n_tensors": self.n_tensors}


def _name_flags(names: list) -> dict:
    joined = set(names)
    def any_sub(*subs):
        return any(any(s in n for s in subs) for n in joined)
    layers = sorted({int(m.group(1)) for n in joined
                     for m in [re.match(r"blk\.(\d+)\.", n)] if m})
    return {
        "is_moe": any_sub("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"),
        "is_mla": any_sub("attn_q_a", "attn_q_b", "attn_kv_a", "attn_kv_b"),
        "has_shared_expert": any_sub("_shexp", "shared_expert"),
        "has_qk_norm": any_sub("attn_q_norm", "attn_k_norm"),
        "has_qkv_bias": any_sub("attn_q.bias", "attn_k.bias", "attn_v.bias"),
        "layers": layers,
    }


def detect_architecture(metadata: Optional[dict] = None,
                        tensor_names: Optional[Iterable[str]] = None) -> DetectedArchitecture:
    metadata = dict(metadata or {})
    names = list(tensor_names or [])
    flags = _name_flags(names)
    raw = metadata.get("general.architecture")
    canon = normalize_arch(raw)
    evidence: list = []

    if canon is not None:
        evidence.append(f"general.architecture={raw!r} -> {canon}")
        confidence = 0.9
        # cross-check tensor heuristics against metadata claim
        meta_moe = canon in _MOE_FAMILIES or int(metadata.get(f"{raw}.expert_count", 0) or 0) > 0 \
            if isinstance(raw, str) else canon in _MOE_FAMILIES
        if flags["is_moe"] and not meta_moe and canon not in _MOE_FAMILIES:
            evidence.append("WARNING: tensor names show MoE stacks but metadata arch is dense")
            confidence = 0.6
        elif flags["is_moe"]:
            evidence.append("tensor names confirm MoE expert stacks")
        is_moe = bool(flags["is_moe"] or canon in _MOE_FAMILIES)
        return DetectedArchitecture(
            architecture=canon, raw_architecture=str(raw) if raw is not None else None,
            is_moe=is_moe, is_hybrid=canon in _HYBRID_HINTS,
            is_mla=flags["is_mla"], has_qk_norm=flags["has_qk_norm"],
            has_qkv_bias=flags["has_qkv_bias"], source="metadata",
            confidence=confidence, evidence=evidence)

    # No (recognized) metadata arch: heuristics from names (+ partial metadata)
    if raw is not None:
        evidence.append(f"unrecognized general.architecture={raw!r}; using heuristics")
    else:
        evidence.append("no general.architecture metadata; using heuristics")

    arch = "unknown"; conf = 0.3
    if flags["is_mla"]:
        arch, conf = "deepseek", 0.85
        evidence.append("MLA projections (attn_q_a/attn_kv_a) present -> deepseek")
    elif flags["is_moe"] and flags["has_qk_norm"]:
        arch, conf = "gemma4", 0.7
        evidence.append("MoE stacks + QK norms -> gemma4")
    elif flags["is_moe"]:
        # qwen-style MoE is the most common stacked-expert GGUF family
        arch, conf = "qwen4moe", 0.65
        evidence.append("MoE stacks without MLA/QK-norm -> qwen4moe (default MoE family)")
    elif flags["has_qk_norm"]:
        arch, conf = "qwen3", 0.65
        evidence.append("QK norms, dense -> qwen3")
    elif flags["has_qkv_bias"]:
        arch, conf = "qwen2", 0.6
        evidence.append("QKV biases, dense -> qwen2")
    elif names:
        arch, conf = "llama", 0.5
        evidence.append("plain llama-style blk.* names, no distinguishing features -> llama")
    if flags["has_shared_expert"] and arch == "unknown":
        arch, conf = "deepseek", 0.75
        evidence.append("shared-expert tensors -> deepseek")
    return DetectedArchitecture(
        architecture=arch, raw_architecture=str(raw) if raw is not None else None,
        is_moe=flags["is_moe"] or arch in _MOE_FAMILIES,
        is_hybrid=arch in _HYBRID_HINTS, is_mla=flags["is_mla"],
        has_qk_norm=flags["has_qk_norm"], has_qkv_bias=flags["has_qkv_bias"],
        source="tensor-heuristics" if names else "fallback",
        confidence=conf, evidence=evidence)


def infer_config(metadata: Optional[dict] = None,
                 tensor_names: Optional[Iterable[str]] = None,
                 detected: Optional[DetectedArchitecture] = None) -> InferredConfig:
    metadata = dict(metadata or {})
    names = list(tensor_names or [])
    det = detected or detect_architecture(metadata, names)
    arch_raw = det.raw_architecture or det.architecture

    def get(*keys):
        for k in keys:
            if k in metadata and metadata[k] is not None:
                return metadata[k]
        # try any arch-prefixed variant
        for k, v in metadata.items():
            suffix = k.split(".", 1)[1] if "." in k else k
            if suffix in keys:
                return v
        return None

    flags = _name_flags(names)
    cfg = InferredConfig(architecture=det.architecture)
    cfg.n_layers = get("block_count", "n_layers") or (len(flags["layers"]) or None)
    cfg.hidden = get("embedding_length", "hidden_size", "n_embd")
    cfg.intermediate = get("feed_forward_length", "intermediate_size", "n_ff")
    cfg.n_heads = get("attention.head_count", "num_attention_heads", "n_head")
    cfg.n_kv_heads = get("attention.head_count_kv", "num_key_value_heads", "n_kv_head")
    cfg.context_length = get("context_length", "max_position_embeddings")
    cfg.rope_theta = get("rope.freq_base", "rope_theta")
    cfg.n_experts = get("expert_count", "num_experts", "n_experts")
    cfg.top_k = get("expert_used_count", "num_experts_per_tok", "top_k")
    # vocab from embedding rows cannot be inferred from names alone; metadata only
    cfg.vocab_size = get("vocab_size")
    # config numbers may arrive as strings from hand-built metadata
    for f in ("n_layers", "hidden", "intermediate", "n_heads", "n_kv_heads",
              "context_length", "n_experts", "top_k", "vocab_size"):
        v = getattr(cfg, f)
        if isinstance(v, str) and v.isdigit():
            setattr(cfg, f, int(v))
    if isinstance(cfg.rope_theta, str):
        try:
            cfg.rope_theta = float(cfg.rope_theta)
        except ValueError:
            cfg.rope_theta = None
    # MoE default: if MoE but expert metadata absent, count router rows is not
    # knowable from names; leave None rather than guessing.
    return cfg


def detect_from_reader(parsed) -> tuple:
    """(DetectedArchitecture, InferredConfig) from a GgufFile-like object
    (has .metadata dict and .tensors list of TensorInfo with .name)."""
    names = [t.name for t in parsed.tensors]
    det = detect_architecture(parsed.metadata, names)
    cfg = infer_config(parsed.metadata, names, det)
    return det, cfg


class WeightNameMapper:
    """Role-grouping mapper over a tensor inventory for one detected arch."""

    def __init__(self, architecture: Optional[str] = None, tensor_names=None):
        self.architecture = architecture
        self._mapper = GgufNameMapper(architecture)
        self._names = list(tensor_names or [])

    def set_names(self, names):
        self._names = list(names)

    def role_of(self, raw_name: str) -> str:
        return self._mapper.role_of(raw_name)

    def is_known(self, raw_name: str) -> bool:
        return self._mapper.is_known(raw_name)

    def map_all(self, names=None) -> dict:
        """{raw_name: logical_role} (upstream returns the inverse)."""
        use = list(names) if names is not None else self._names
        return {n: self._mapper.role_of(n) for n in use}

    def unknown(self, names=None) -> list:
        use = list(names) if names is not None else self._names
        return [n for n in use if not self._mapper.is_known(n)]

    def by_layer(self) -> dict:
        out: dict = {}
        for n in self._names:
            mt = parse_tensor_name(n, self.architecture)
            key = mt.layer if mt.layer is not None else "global"
            out.setdefault(key, {})[n] = mt.role
        return out

    def grouped_roles(self) -> dict:
        out: dict = {}
        for raw, role in self.map_all().items():
            out.setdefault(role, []).append(raw)
        return out


def map_tensor_names(tensor_names, architecture: Optional[str] = None) -> dict:
    return WeightNameMapper(architecture, tensor_names).map_all()


_REQUIRED_GLOBAL = ("token_embd.weight", "output_norm.weight", "output.weight")
_REQUIRED_LAYER_DENSE = (
    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "ffn_norm.weight", "ffn_gate.weight",
    "ffn_up.weight", "ffn_down.weight",
)
_REQUIRED_LAYER_MOE = (
    "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_output.weight", "ffn_norm.weight", "ffn_gate_inp.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
)


def validate_completeness(metadata=None, tensor_names=None,
                          detected=None, n_layers=None) -> CompletenessReport:
    names = list(tensor_names or [])
    name_set = set(names)
    det = detected or detect_architecture(metadata, names)
    mapper = WeightNameMapper(det.architecture, names)
    unknown = mapper.unknown()
    flags = _name_flags(names)
    layers = n_layers if n_layers is not None else (flags["layers"] or [])
    missing: list = []
    for req in _REQUIRED_GLOBAL:
        if req not in name_set:
            # lm_head may be tied to embeddings in some files (no output.weight)
            if req == "output.weight" and "token_embd.weight" in name_set:
                continue
            missing.append(f"global:{req}")
    required = _REQUIRED_LAYER_MOE if det.is_moe else _REQUIRED_LAYER_DENSE
    for ly in layers:
        for suffix in required:
            full = f"blk.{ly}.{suffix}"
            if full not in name_set:
                missing.append(full)
    return CompletenessReport(
        architecture=det.architecture, ok=not missing,
        missing=missing, present_layers=layers,
        unknown_names=unknown, n_tensors=len(names))
