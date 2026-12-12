"""MoE configuration & router specification (ATLAS-361).

:class:`MoEConfig` is the single, validated description of a Mixture-of-Experts
layer's routing contract that every other ``atlas.moe`` component consumes:

* ``num_experts``       routed experts per MoE layer
* ``top_k``             experts selected per token
* ``norm_topk_prob``    renormalise the selected weights to sum to 1
* ``shared_experts``    always-on shared experts (Qwen2MoE / DeepSeek)
* ``routing_func``      ``"softmax"`` or ``"sigmoid"`` gate scoring

plus the geometry a loader/planner needs (expert FFN width, shared FFN width,
leading dense layers, routed scaling, DeepSeek group-limited routing, gate
bias). It is parsed from GGUF metadata (``{arch}.expert_count`` ...) for the
eight supported GGUF MoE families, or from a Hugging Face ``config.json``.

Parsing is strict: contradictory or impossible settings (``top_k >
num_experts``, a group count that does not divide the experts, an unknown
gating function id, bool/float/negative counts) raise
:class:`MoEConfigError` naming the offending field - nothing is clamped or
guessed. A dense model yields ``None`` from :func:`maybe_from_gguf`.

Pass token for the CLI self-check: ``ATLAS-361 PASS``.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

__all__ = [
    "MoEConfig",
    "MoEConfigError",
    "MOE_FAMILIES",
    "ROUTING_FUNCS",
    "is_moe_gguf",
    "from_gguf_metadata",
    "maybe_from_gguf",
    "from_hf_config",
    "main",
]

PASS_TOKEN = "ATLAS-361 PASS"
ROUTING_FUNCS = ("softmax", "sigmoid")
# llama.cpp ``expert_gating_func`` enum: 0 = unspecified, 1 = softmax, 2 = sigmoid.
_GATING_IDS = {1: "softmax", 2: "sigmoid"}


class MoEConfigError(ValueError):
    """A MoE setting is missing, mistyped or contradictory."""

    code = "INVALID_MOE_CONFIG"
    subsystem = "MOE"

    def __init__(self, field: str, value: Any, reason: str):
        self.field, self.value, self.reason = field, value, reason
        super().__init__(f"{field}={value!r}: {reason}")

    def to_dict(self) -> dict:
        return {"code": self.code, "subsystem": self.subsystem, "field": self.field,
                "value": self.value, "reason": self.reason}


@dataclass(frozen=True)
class _Family:
    """Per-architecture defaults for facts GGUF does not store explicitly."""

    arch: str
    norm_topk_prob: bool      # default when ``expert_weights_norm`` is absent
    routing_func: str         # default when ``expert_gating_func`` is absent
    gate_bias: bool = False   # router logits carry a learned bias (gpt-oss)
    has_shared: bool = False  # qwen2moe: shared expert implied by its FFN-length key


# The eight GGUF MoE architecture families. ``norm_topk_prob`` defaults follow the
# reference implementations: Mixtral-style routers softmax over only the selected
# logits, which is exactly renormalised top-k weights.
MOE_FAMILIES: dict = {
    "llama": _Family("llama", True, "softmax"),            # Mixtral / Llama-MoE
    "qwen2moe": _Family("qwen2moe", False, "softmax", has_shared=True),
    "qwen3moe": _Family("qwen3moe", True, "softmax"),
    "deepseek2": _Family("deepseek2", False, "softmax"),   # V2 softmax; V3 sets sigmoid in metadata
    "olmoe": _Family("olmoe", False, "softmax"),
    "granitemoe": _Family("granitemoe", True, "softmax"),
    "phimoe": _Family("phimoe", True, "softmax"),
    "gpt-oss": _Family("gpt-oss", True, "softmax", gate_bias=True),
}
_ARCH_ALIASES = {"mixtral": "llama", "gptoss": "gpt-oss", "gpt_oss": "gpt-oss", "deepseek-v2": "deepseek2",
                 "deepseek_v2": "deepseek2", "qwen2_moe": "qwen2moe", "qwen3_moe": "qwen3moe"}


@dataclass(frozen=True)
class MoEConfig:
    num_experts: int
    top_k: int
    norm_topk_prob: bool = True
    shared_experts: int = 0
    routing_func: str = "softmax"
    expert_ffn_dim: Optional[int] = None
    shared_ffn_dim: Optional[int] = None
    first_dense_layers: int = 0
    routed_scale: float = 1.0
    n_group: int = 1
    topk_group: int = 1
    gate_bias: bool = False
    arch: Optional[str] = None

    def __post_init__(self) -> None:
        _int("num_experts", self.num_experts, minimum=1)
        _int("top_k", self.top_k, minimum=1)
        _int("shared_experts", self.shared_experts, minimum=0)
        _int("first_dense_layers", self.first_dense_layers, minimum=0)
        _int("n_group", self.n_group, minimum=1)
        _int("topk_group", self.topk_group, minimum=1)
        for name in ("expert_ffn_dim", "shared_ffn_dim"):
            v = getattr(self, name)
            if v is not None:
                _int(name, v, minimum=1)
        for name in ("norm_topk_prob", "gate_bias"):
            if not isinstance(getattr(self, name), bool):
                raise MoEConfigError(name, getattr(self, name), "must be a bool")
        if self.routing_func not in ROUTING_FUNCS:
            raise MoEConfigError("routing_func", self.routing_func, f"must be one of {ROUTING_FUNCS}")
        if isinstance(self.routed_scale, bool) or not isinstance(self.routed_scale, (int, float)) \
                or not self.routed_scale > 0 or self.routed_scale != self.routed_scale \
                or self.routed_scale == float("inf"):
            raise MoEConfigError("routed_scale", self.routed_scale, "must be a finite number > 0")
        if self.top_k > self.num_experts:
            raise MoEConfigError("top_k", self.top_k, f"cannot exceed num_experts ({self.num_experts})")
        if self.num_experts % self.n_group != 0:
            raise MoEConfigError("n_group", self.n_group, f"must divide num_experts ({self.num_experts})")
        if self.topk_group > self.n_group:
            raise MoEConfigError("topk_group", self.topk_group, f"cannot exceed n_group ({self.n_group})")
        reachable = self.topk_group * (self.num_experts // self.n_group)
        if self.top_k > reachable:
            raise MoEConfigError("top_k", self.top_k,
                                 f"only {reachable} experts are reachable with topk_group={self.topk_group}")

    # ------------------------------------------------------------------ derived
    @property
    def experts_per_group(self) -> int:
        return self.num_experts // self.n_group

    @property
    def is_grouped(self) -> bool:
        return self.n_group > 1

    @property
    def active_experts(self) -> int:
        """Experts that run for one token: routed top-k plus the shared ones."""
        return self.top_k + self.shared_experts

    @property
    def sparsity(self) -> float:
        """Fraction of routed experts idle for a token (0 = dense, ->1 = very sparse)."""
        return 1.0 - self.top_k / self.num_experts

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MoEConfig":
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise MoEConfigError("config", unknown, "unknown field(s)")
        return cls(**dict(data))


def _int(name: str, value: Any, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise MoEConfigError(name, value, "must be an integer")
    if value < minimum:
        raise MoEConfigError(name, value, f"must be >= {minimum}")
    return value


def _opt_int(meta: Mapping[str, Any], key: str, *, minimum: int = 0) -> Optional[int]:
    if key not in meta:
        return None
    return _int(key, meta[key], minimum=minimum)


# --------------------------------------------------------------------------- GGUF
def _arch_of(meta: Mapping[str, Any]) -> str:
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise MoEConfigError("general.architecture", arch, "missing or not a string")
    arch = arch.lower()
    return _ARCH_ALIASES.get(arch, arch)


def is_moe_gguf(meta: Mapping[str, Any]) -> bool:
    """True when the metadata declares more than one expert for its architecture."""
    try:
        arch = _arch_of(meta)
    except MoEConfigError:
        return False
    count = meta.get(f"{arch}.expert_count")
    return isinstance(count, int) and not isinstance(count, bool) and count > 1


def from_gguf_metadata(meta: Mapping[str, Any]) -> MoEConfig:
    """Parse a MoE config from GGUF key/value metadata (raises for a dense model)."""
    arch = _arch_of(meta)
    p = f"{arch}."
    if f"{p}expert_count" not in meta:
        raise MoEConfigError(f"{p}expert_count", None, "missing: this is not a MoE model")
    fam = MOE_FAMILIES.get(arch)
    num_experts = _int(f"{p}expert_count", meta[f"{p}expert_count"], minimum=1)
    if num_experts < 2:
        raise MoEConfigError(f"{p}expert_count", num_experts, "a MoE layer needs at least 2 experts")
    used = _opt_int(meta, f"{p}expert_used_count", minimum=1)
    if used is None:
        raise MoEConfigError(f"{p}expert_used_count", None, "missing (top_k is required)")

    gating = meta.get(f"{p}expert_gating_func")
    if gating is None:
        routing = fam.routing_func if fam else "softmax"
    elif isinstance(gating, bool) or not isinstance(gating, int) or gating not in _GATING_IDS:
        raise MoEConfigError(f"{p}expert_gating_func", gating, "must be 1 (softmax) or 2 (sigmoid)")
    else:
        routing = _GATING_IDS[gating]

    norm = meta.get(f"{p}expert_weights_norm")
    if norm is None:
        norm = fam.norm_topk_prob if fam else True
    elif not isinstance(norm, bool):
        if isinstance(norm, int) and norm in (0, 1):
            norm = bool(norm)
        else:
            raise MoEConfigError(f"{p}expert_weights_norm", norm, "must be a bool")

    shared_ffn = _opt_int(meta, f"{p}expert_shared_feed_forward_length", minimum=1)
    shared = _opt_int(meta, f"{p}expert_shared_count", minimum=0)
    if shared is None:
        shared = 1 if (fam and fam.has_shared and shared_ffn) else 0

    scale = meta.get(f"{p}expert_weights_scale", 1.0)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise MoEConfigError(f"{p}expert_weights_scale", scale, "must be a number")
    n_group = _opt_int(meta, f"{p}expert_group_count", minimum=1) or 1
    topk_group = _opt_int(meta, f"{p}expert_group_used_count", minimum=1) or 1

    # DeepSeek-V3 style: sigmoid gating carries an aux-loss-free selection bias.
    gate_bias = bool(fam.gate_bias) if fam else False
    if arch == "deepseek2" and routing == "sigmoid":
        gate_bias = True

    return MoEConfig(
        num_experts=num_experts, top_k=used, norm_topk_prob=norm, shared_experts=shared, routing_func=routing,
        expert_ffn_dim=_opt_int(meta, f"{p}expert_feed_forward_length", minimum=1), shared_ffn_dim=shared_ffn,
        first_dense_layers=_opt_int(meta, f"{p}leading_dense_block_count", minimum=0) or 0,
        routed_scale=float(scale), n_group=n_group, topk_group=topk_group, gate_bias=gate_bias, arch=arch)


def maybe_from_gguf(meta: Mapping[str, Any]) -> Optional[MoEConfig]:
    """:func:`from_gguf_metadata` for MoE models, ``None`` for dense ones."""
    return from_gguf_metadata(meta) if is_moe_gguf(meta) else None


# --------------------------------------------------------------------------- HF
_HF_EXPERTS = ("num_local_experts", "num_experts", "n_routed_experts")
# Hugging Face ``model_type`` (underscores/dashes removed) -> GGUF family id.
_HF_TYPES = {"mixtral": "llama", "qwen2moe": "qwen2moe", "qwen3moe": "qwen3moe", "deepseekv2": "deepseek2",
             "deepseekv3": "deepseek2", "olmoe": "olmoe", "granitemoe": "granitemoe", "phimoe": "phimoe",
             "gptoss": "gpt-oss"}


def from_hf_config(cfg: Mapping[str, Any]) -> MoEConfig:
    """Parse a MoE config from a Hugging Face ``config.json`` mapping."""
    key = next((k for k in _HF_EXPERTS if k in cfg), None)
    if key is None:
        raise MoEConfigError("num_local_experts", None, "missing: this is not a MoE model")
    if "num_experts_per_tok" not in cfg:
        raise MoEConfigError("num_experts_per_tok", None, "missing (top_k is required)")
    model_type = str(cfg.get("model_type", "")).lower()
    arch = _HF_TYPES.get(model_type.replace("_", "").replace("-", ""), model_type) or None
    fam = MOE_FAMILIES.get(arch) if arch else None
    norm = cfg.get("norm_topk_prob", fam.norm_topk_prob if fam else True)
    scoring = cfg.get("scoring_func", fam.routing_func if fam else "softmax")
    shared = cfg.get("n_shared_experts", 0) or 0
    shared_ffn = cfg.get("shared_expert_intermediate_size")
    if not shared and shared_ffn:
        shared = 1
    n_group = cfg.get("n_group") or 1
    return MoEConfig(
        num_experts=cfg[key], top_k=cfg["num_experts_per_tok"], norm_topk_prob=norm, shared_experts=shared,
        routing_func=scoring, expert_ffn_dim=cfg.get("moe_intermediate_size"), shared_ffn_dim=shared_ffn,
        first_dense_layers=cfg.get("first_k_dense_replace", 0) or 0,
        routed_scale=float(cfg.get("routed_scaling_factor", 1.0)), n_group=n_group,
        topk_group=cfg.get("topk_group") or 1, gate_bias=bool(fam.gate_bias) if fam else False, arch=arch)


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[list] = None) -> int:
    """``python -m atlas.moe.config MODEL.gguf|config.json`` prints the parsed config."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1:
        print("usage: python -m atlas.moe.config MODEL.gguf | config.json", file=sys.stderr)
        return 2
    path = argv[0]
    try:
        if path.lower().endswith(".gguf"):
            from atlas.sources.gguf_source import GgufTensorSource

            with GgufTensorSource(path) as src:
                cfg = maybe_from_gguf(src.metadata())
            if cfg is None:
                print(json.dumps({"moe": False, "path": path}))
                return 1
        else:
            with open(path, encoding="utf-8") as fh:
                cfg = from_hf_config(json.load(fh))
    except MoEConfigError as exc:
        print(json.dumps({"moe": False, "error": exc.to_dict()}), file=sys.stderr)
        return 1
    print(json.dumps({"moe": True, "config": cfg.to_dict()}, indent=2))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
