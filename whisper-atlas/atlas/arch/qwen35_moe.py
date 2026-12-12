"""ATLAS-387: Qwen3.5-MoE & Qwen4Exp 256-expert architecture plugins.

Two ``ModelArchitecture`` plugins mirroring the ATLAS-079 contract
(``arch_name`` / ``required_tensors`` / ``validate``):

* ``Qwen35MoEArchitecture`` — canonical id ``qwen35moe``
* ``Qwen4ExpArchitecture`` — canonical id ``qwen4exp``

Both are Qwen2-style dense attention (with QK-RMSNorm weights) whose FFN is
a 256-expert MoE: stacked ``ffn_*_exps`` tensors (GGUF) or per-expert
tensors (HF) are both accepted, plus an always-on shared expert.
``moe_ffn_forward`` is the lazy reference MoE forward: softmax routing,
top-k selection, and SwiGLU computed **only for selected experts**
(unselected expert rows are never read — verified by NaN-poisoning them
in tests), with the shared expert added unweighted.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping, Optional

import torch
import torch.nn.functional as F

from atlas.arch.identify import identify
from atlas.interfaces import (  # noqa: E402
    CompatibilityLevel,
    CompatibilityReport,
    ModelArchitecture,
    TensorInfo,
    TensorSource,
)

FLOAT_DTYPES = frozenset({"F32", "F16", "BF16"})
WEIGHT_DTYPES = FLOAT_DTYPES | {"I8", "Q8_0", "Q4_0", "Q4_K", "Q6_K", "Q5_K", "Q5_0", "Q5_1"}


class QwenMoEConfigError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("; ".join(problems))


@dataclass(frozen=True)
class QwenMoEConfig:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    max_position_embeddings: int
    vocab_size: Optional[int]
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    tie_word_embeddings: bool = False
    shared_expert: bool = True
    qk_norm: bool = True

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def parse_config(raw: Mapping[str, Any]) -> QwenMoEConfig:
    problems: list[str] = []

    def req_int(key, *aliases, default=None):
        for k in (key, *aliases):
            if k in raw:
                v = raw[k]
                break
        else:
            if default is not None:
                return default
            problems.append(f"missing required config key {key}")
            return 0
        if not _is_int(v) or v <= 0:
            problems.append(f"config {key} must be a positive int, got {v!r}")
            return 0
        return v

    hidden = req_int("hidden_size", "embedding_length")
    layers = req_int("num_hidden_layers", "block_count")
    heads = req_int("num_attention_heads", "attention.head_count")
    kv_heads = req_int("num_key_value_heads", "attention.head_count_kv", default=heads)
    inter = req_int("intermediate_size", "feed_forward_length")
    moe_inter = req_int("moe_intermediate_size", "expert_feed_forward_length", default=inter)
    max_pos = req_int("max_position_embeddings", "context_length", default=32768)
    n_experts = req_int("num_experts", "n_experts", "expert_count", default=256)
    topk = req_int("num_experts_per_tok", "top_k", "expert_used_count", default=8)
    vocab = raw.get("vocab_size")
    if problems:
        raise QwenMoEConfigError(problems)
    # Overflow guards: expected-tensor enumeration and per-expert checks are
    # linear in these counts — unbounded values would hang validation.
    if layers > 4096:
        raise QwenMoEConfigError([f"num_hidden_layers {layers} exceeds sanity cap 4096"])
    if n_experts > 65536:
        raise QwenMoEConfigError([f"num_experts {n_experts} exceeds sanity cap 65536"])
    if heads and hidden % heads:
        raise QwenMoEConfigError([f"hidden_size {hidden} not divisible by num_attention_heads {heads}"])
    if not (1 <= topk <= n_experts):
        raise QwenMoEConfigError([f"num_experts_per_tok {topk} outside [1,{n_experts}]"])
    return QwenMoEConfig(
        hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=kv_heads, intermediate_size=inter,
        moe_intermediate_size=moe_inter, num_experts=n_experts,
        num_experts_per_tok=topk, max_position_embeddings=max_pos,
        vocab_size=int(vocab) if _is_int(vocab) else None,
        rms_norm_eps=float(raw.get("rms_norm_eps", raw.get("attention.layer_norm_rms_epsilon", 1e-6))),
        rope_theta=float(raw.get("rope_theta", raw.get("rope.freq_base", 1000000.0))),
        tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
        shared_expert=bool(raw.get("shared_expert", raw.get("n_shared_experts", 1))),
        qk_norm=bool(raw.get("use_qk_norm", raw.get("qk_norm", True))),
    )


def _prefix(n: int) -> str:
    return f"model.layers.{n}"


def expected_tensors(cfg: QwenMoEConfig) -> dict[str, tuple[int, ...]]:
    """HF-style names/shapes for dense tensors + stacked MoE tensors."""
    h, kv = cfg.hidden_size, cfg.kv_dim
    out: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab_size or 0, h),
        "model.norm.weight": (h,),
    }
    if not cfg.tie_word_embeddings:
        out["lm_head.weight"] = (cfg.vocab_size or 0, h)
    for n in range(cfg.num_hidden_layers):
        p = _prefix(n)
        out.update({
            f"{p}.input_layernorm.weight": (h,),
            f"{p}.post_attention_layernorm.weight": (h,),
            f"{p}.self_attn.q_proj.weight": (h, h),
            f"{p}.self_attn.k_proj.weight": (kv, h),
            f"{p}.self_attn.v_proj.weight": (kv, h),
            f"{p}.self_attn.o_proj.weight": (h, h),
            f"{p}.mlp.gate.weight": (cfg.num_experts, h),
            f"{p}.mlp.experts.gate_up_proj": (cfg.num_experts, 2 * cfg.moe_intermediate_size, h),
            f"{p}.mlp.experts.down_proj": (cfg.num_experts, h, cfg.moe_intermediate_size),
        })
        if cfg.qk_norm:
            out[f"{p}.self_attn.q_norm.weight"] = (cfg.head_dim,)
            out[f"{p}.self_attn.k_norm.weight"] = (cfg.head_dim,)
        if cfg.shared_expert:
            out[f"{p}.mlp.shared_expert.gate_proj.weight"] = (cfg.moe_intermediate_size, h)
            out[f"{p}.mlp.shared_expert.up_proj.weight"] = (cfg.moe_intermediate_size, h)
            out[f"{p}.mlp.shared_expert.down_proj.weight"] = (h, cfg.moe_intermediate_size)
    return out


def _config_mapping(source: TensorSource) -> Mapping[str, Any]:
    meta = source.metadata() or {}
    if "general.architecture" in meta:  # GGUF kv
        arch = str(meta["general.architecture"]).strip().lower()
        raw: dict[str, Any] = {"model_type": arch}
        amap = {
            "hidden_size": "embedding_length", "num_hidden_layers": "block_count",
            "num_attention_heads": "attention.head_count",
            "num_key_value_heads": "attention.head_count_kv",
            "intermediate_size": "feed_forward_length",
            "moe_intermediate_size": "expert_feed_forward_length",
            "num_experts": "expert_count", "num_experts_per_tok": "expert_used_count",
            "max_position_embeddings": "context_length",
            "rms_norm_eps": "attention.layer_norm_rms_epsilon",
            "rope_theta": "rope.freq_base",
        }
        for canon, suffix in amap.items():
            for key in (f"{arch}.{suffix}", suffix):
                if key in meta:
                    raw[canon] = meta[key]
                    break
        return raw
    cfg = meta.get("config")
    if isinstance(cfg, Mapping):
        return cfg
    # SafetensorsSource-style metadata: config may live beside a config.json
    # the source exposes via metadata()["config"]; fall back to meta itself.
    return meta


class _BaseQwenMoE(ModelArchitecture):
    ARCH = ""
    ALIASES: frozenset[str] = frozenset()

    def arch_name(self) -> str:
        return self.ARCH

    def required_tensors(self, config: dict[str, Any]) -> list[str]:
        cfg = parse_config(config)
        return list(expected_tensors(cfg))

    def _accepted_archs(self) -> frozenset[str]:
        return frozenset({self.ARCH}) | self.ALIASES

    def validate(self, source: TensorSource) -> CompatibilityReport:
        fmt = source.format_name()
        try:
            tensors = source.list_tensors()
            raw = _config_mapping(source)
        except Exception as exc:  # noqa: BLE001 - clean negative report
            return CompatibilityReport(fmt, None, CompatibilityLevel.DISCOVERED, False,
                                       [f"source unreadable: {type(exc).__name__}: {exc}"])
        ident = identify(raw)
        # identify() only knows its own KNOWN_ARCHITECTURES set, which may lag
        # new plugins: also accept this plugin's canonical ids (and aliases)
        # taken directly from the raw model_type/general.architecture value.
        raw_arch = str(raw.get("model_type") or raw.get("general.architecture") or "").strip().lower()
        alias_map = {a: self.ARCH for a in self._accepted_archs()}
        raw_canon = alias_map.get(raw_arch)
        if ident.arch not in self._accepted_archs() and raw_canon is None:
            why = (f"architecture is {ident.arch!r}, not {self.ARCH!r}" if ident.arch
                   else f"architecture not identified: {ident.reason}")
            return CompatibilityReport(fmt, ident.arch, CompatibilityLevel.PARSED, False, [why])
        try:
            cfg = parse_config(raw)
        except QwenMoEConfigError as exc:
            return CompatibilityReport(fmt, self.ARCH, CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
                                       False, exc.problems)
        by_name = {t.name: t for t in tensors}
        reasons: list[str] = []
        expected = expected_tensors(cfg)
        for hf_name, shape in expected.items():
            if ".mlp.experts." in hf_name:
                continue  # checked as a group below (stacked or per-expert)
            t = by_name.get(hf_name) or self._gguf_alt(hf_name, by_name, cfg)
            if t is None:
                # GGUF stacked naming alternative for the router gate.
                reasons.append(f"missing required tensor {hf_name!r}")
                continue
            if tuple(t.shape) not in (shape, shape[::-1]):
                reasons.append(f"tensor {t.name!r} has shape {tuple(t.shape)}, expected {shape}")
            if t.dtype not in WEIGHT_DTYPES:
                reasons.append(f"tensor {t.name!r} has unsupported dtype {t.dtype!r}")
        reasons += self._check_experts(by_name, cfg)
        if reasons:
            return CompatibilityReport(fmt, self.ARCH, CompatibilityLevel.ARCHITECTURE_RECOGNIZED,
                                       False, reasons)
        return CompatibilityReport(fmt, self.ARCH, CompatibilityLevel.TENSORS_SUPPORTED, True, [])

    @staticmethod
    def _gguf_alt(hf_name: str, by_name: dict, cfg: QwenMoEConfig):
        # Map a few HF names to their GGUF counterparts when present.
        alt = (hf_name.replace("model.embed_tokens.weight", "token_embd.weight")
               .replace("model.norm.weight", "output_norm.weight")
               .replace("lm_head.weight", "output.weight")
               .replace(".input_layernorm.weight", ".attn_norm.weight")
               .replace(".post_attention_layernorm.weight", ".ffn_norm.weight")
               .replace(".self_attn.q_proj.weight", ".attn_q.weight")
               .replace(".self_attn.k_proj.weight", ".attn_k.weight")
               .replace(".self_attn.v_proj.weight", ".attn_v.weight")
               .replace(".self_attn.o_proj.weight", ".attn_output.weight")
               .replace(".mlp.gate.weight", ".ffn_gate_inp.weight")
               .replace(".mlp.shared_expert.gate_proj.weight", ".ffn_shared_expert_gate.weight")
               .replace(".mlp.shared_expert.up_proj.weight", ".ffn_shared_expert_up.weight")
               .replace(".mlp.shared_expert.down_proj.weight", ".ffn_shared_expert_down.weight"))
        return by_name.get(alt)

    def _check_experts(self, by_name: dict, cfg: QwenMoEConfig) -> list[str]:
        reasons: list[str] = []
        h, em = cfg.hidden_size, cfg.moe_intermediate_size
        for n in range(cfg.num_hidden_layers):
            p = _prefix(n)
            stacked = [
                (by_name.get(f"{p}.mlp.experts.gate_up_proj")
                 or by_name.get(f"blk.{n}.ffn_gate_exps.weight")
                 or by_name.get(f"blk.{n}.ffn_up_exps.weight")),
            ]
            gate_stack = (by_name.get(f"{p}.mlp.experts.gate_proj")
                          or by_name.get(f"blk.{n}.ffn_gate_exps.weight"))
            up_stack = (by_name.get(f"{p}.mlp.experts.up_proj")
                        or by_name.get(f"blk.{n}.ffn_up_exps.weight"))
            down_stack = (by_name.get(f"{p}.mlp.experts.down_proj")
                          or by_name.get(f"blk.{n}.ffn_down_exps.weight"))
            fused = by_name.get(f"{p}.mlp.experts.gate_up_proj")
            if fused is not None and down_stack is not None:
                want = (cfg.num_experts, 2 * cfg.moe_intermediate_size, h)
                if tuple(fused.shape) not in (want, want[::-1]):
                    reasons.append(f"fused expert stack {fused.name!r} shape {tuple(fused.shape)}, expected {want}")
                if tuple(down_stack.shape) not in ((cfg.num_experts, h, em), (cfg.num_experts, em, h)):
                    reasons.append(f"expert down stack {down_stack.name!r} shape {tuple(down_stack.shape)}")
                continue
            if gate_stack is not None and up_stack is not None and down_stack is not None:
                for t, want in ((gate_stack, (cfg.num_experts, em, h)),
                                (up_stack, (cfg.num_experts, em, h)),
                                (down_stack, (cfg.num_experts, h, em))):
                    if tuple(t.shape) not in (want, want[::-1]):
                        reasons.append(f"expert stack {t.name!r} shape {tuple(t.shape)}, expected {want}")
            else:
                # Per-expert HF layout: every expert must be present.
                missing = []
                for e in range(cfg.num_experts):
                    for proj, want in (("gate_proj", (em, h)), ("up_proj", (em, h)),
                                       ("down_proj", (h, em))):
                        t = by_name.get(f"{p}.mlp.experts.{e}.{proj}.weight")
                        if t is None:
                            missing.append(f"{p}.mlp.experts.{e}.{proj}.weight")
                        elif tuple(t.shape) not in (want, want[::-1]):
                            reasons.append(f"expert tensor {t.name!r} shape {tuple(t.shape)}, expected {want}")
                if missing:
                    reasons.append(f"missing {len(missing)} expert tensors under {p}.mlp.experts "
                                   f"(first: {missing[0]!r})")
        return reasons


class Qwen35MoEArchitecture(_BaseQwenMoE):
    ARCH = "qwen35moe"
    ALIASES = frozenset({"qwen3_5moe", "qwen3.5moe", "qwen35-moe"})


class Qwen4ExpArchitecture(_BaseQwenMoE):
    ARCH = "qwen4exp"
    ALIASES = frozenset({"qwen4-exp", "qwen4expmoe"})


# --- lazy MoE forward ----------------------------------------------------------

def moe_ffn_forward(x: torch.Tensor, router_weight: torch.Tensor,
                    expert_gate: torch.Tensor, expert_up: torch.Tensor,
                    expert_down: torch.Tensor, *, top_k: int = 8,
                    shared: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
                    ) -> torch.Tensor:
    """Lazy top-k MoE FFN: only selected experts are computed.

    Shapes: ``x`` (..., hidden); ``router_weight`` (E, hidden);
    ``expert_gate/up`` (E, moe_inter, hidden); ``expert_down`` (E, hidden,
    moe_inter). Routing: softmax over experts, top-k, weights renormalized
    to sum 1. Experts are visited only when selected by some token, so
    unselected rows are never read.
    """
    if expert_gate.ndim != 3 or expert_up.shape != expert_gate.shape \
            or expert_down.shape != (expert_gate.shape[0], expert_gate.shape[2], expert_gate.shape[1]):
        raise ValueError("expert stacks must be (E, mi, h), (E, mi, h), (E, h, mi)")
    E = expert_gate.shape[0]
    if router_weight.shape != (E, x.shape[-1]):
        raise ValueError(f"router shape {tuple(router_weight.shape)} != ({E},{x.shape[-1]})")
    if not (1 <= top_k <= E):
        raise ValueError(f"top_k {top_k} outside [1,{E}]")
    flat = x.reshape(-1, x.shape[-1]).to(router_weight.dtype)
    probs = torch.softmax(flat @ router_weight.T, dim=-1)
    topw, topi = torch.topk(probs, k=top_k, dim=-1)
    topw = topw / topw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(flat)
    for e in torch.unique(topi).tolist():
        sel = topi == e  # (tokens, top_k) bool
        token_idx, slot_idx = torch.nonzero(sel, as_tuple=True)
        if token_idx.numel() == 0:
            continue
        xe = flat[token_idx]
        hidden = F.silu(xe @ expert_gate[e].T) * (xe @ expert_up[e].T)
        ye = hidden @ expert_down[e].T
        out.index_add_(0, token_idx, ye * topw[token_idx, slot_idx].unsqueeze(-1))
    if shared is not None:
        sg, su, sd = shared
        out = out + (F.silu(flat @ sg.T) * (flat @ su.T)) @ sd.T
    return out.view(*x.shape[:-1], x.shape[-1]).to(x.dtype)
