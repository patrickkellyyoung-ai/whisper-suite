"""ATLAS-383: universal decoder-only transformer over packed quantized weights.

One execution engine for every registered dense or MoE architecture:

* **Architecture registry** (`ArchSpec`): llama, mistral, qwen2 (qkv bias) and
  mixtral (top-k MoE) are registered; `register_architecture` adds more. A spec
  names each logical tensor under both the HF/safetensors and the llama.cpp/GGUF
  conventions and fixes the RoPE flavour per container (HF half-split "neox";
  llama.cpp interleaved "norm" for llama/mistral/mixtral, "neox" for qwen2).
* **Real packed linears**: F32/F16/BF16 tensors become `DenseLinear`; GGML Q4_K
  and Q8_0 tensors stay packed in memory (`PackedLinear`/`PackedEmbedding`) and
  are decoded block-row by block-row at use, never as a whole dequantized
  matrix. Decoding reuses the repo's `cuda_q4_k` decoder (validated against
  gguf-py) and an exact Q8_0 decoder.
* **Hybrid placement** (`Placement`): embedding, each layer and the head can sit
  on any mix of `cpu`, `cuda:0`, `cuda:1`; the hidden state hops devices at
  layer boundaries and `last_transfers` counts the hops.
* **MoE**: Mixtral-style router -> softmax -> top-k -> renormalised weights,
  experts evaluated only for the tokens routed to them.

NOTE: `atlas.backends.quant_linear.QuantLinear` (ATLAS-353) decodes every GGML
type with one generic "payload - 128" formula that matches no real GGML block
format, so it cannot be used to run real quantized models; this module decodes
the real formats instead.

Maths (float32): RMSNorm, GQA with causal softmax attention, SwiGLU.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.backends.cuda_q4_k import BLOCK_BYTES as Q4K_BYTES
from atlas.backends.cuda_q4_k import QK_K, dequantize_q4_k_blocks

Q8_0_BLOCK, Q8_0_BYTES = 32, 34
_DENSE = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
_PACKED = {"Q4_K": (QK_K, Q4K_BYTES), "Q8_0": (Q8_0_BLOCK, Q8_0_BYTES)}
ROW_CHUNK = 256


class UniversalTransformerError(ValueError):
    pass


# ------------------------------------------------------------------ architecture registry
@dataclass(frozen=True)
class MoeNames:
    router: tuple
    gate: tuple  # templates with {l} and {e}
    up: tuple
    down: tuple


@dataclass(frozen=True)
class ArchSpec:
    name: str
    names: Mapping[str, tuple]
    aliases: tuple = ()
    qkv_bias: bool = False
    rope_hf: str = "neox"
    rope_gguf: str = "norm"
    moe: Optional[MoeNames] = None


def _dense_names(qkv_bias: bool) -> dict:
    n = {
        "embed": ("model.embed_tokens.weight", "token_embd.weight"),
        "final_norm": ("model.norm.weight", "output_norm.weight"),
        "lm_head": ("lm_head.weight", "output.weight"),
        "attn_norm": ("model.layers.{l}.input_layernorm.weight", "blk.{l}.attn_norm.weight"),
        "q": ("model.layers.{l}.self_attn.q_proj.weight", "blk.{l}.attn_q.weight"),
        "k": ("model.layers.{l}.self_attn.k_proj.weight", "blk.{l}.attn_k.weight"),
        "v": ("model.layers.{l}.self_attn.v_proj.weight", "blk.{l}.attn_v.weight"),
        "o": ("model.layers.{l}.self_attn.o_proj.weight", "blk.{l}.attn_output.weight"),
        "ffn_norm": ("model.layers.{l}.post_attention_layernorm.weight", "blk.{l}.ffn_norm.weight"),
        "gate": ("model.layers.{l}.mlp.gate_proj.weight", "blk.{l}.ffn_gate.weight"),
        "up": ("model.layers.{l}.mlp.up_proj.weight", "blk.{l}.ffn_up.weight"),
        "down": ("model.layers.{l}.mlp.down_proj.weight", "blk.{l}.ffn_down.weight"),
    }
    if qkv_bias:
        n.update({
            "q_bias": ("model.layers.{l}.self_attn.q_proj.bias", "blk.{l}.attn_q.bias"),
            "k_bias": ("model.layers.{l}.self_attn.k_proj.bias", "blk.{l}.attn_k.bias"),
            "v_bias": ("model.layers.{l}.self_attn.v_proj.bias", "blk.{l}.attn_v.bias"),
        })
    return n


_MIXTRAL_MOE = MoeNames(
    router=("model.layers.{l}.block_sparse_moe.gate.weight", "blk.{l}.ffn_gate_inp.weight"),
    gate=("model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight", "blk.{l}.ffn_gate.{e}.weight"),
    up=("model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight", "blk.{l}.ffn_up.{e}.weight"),
    down=("model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight", "blk.{l}.ffn_down.{e}.weight"),
)

_REGISTRY: dict = {}


def _key(name: str) -> str:
    return str(name).strip().lower()


def register_architecture(spec: ArchSpec, *, replace: bool = False) -> ArchSpec:
    keys = [_key(spec.name)] + [_key(a) for a in spec.aliases]
    if not replace:
        taken = [k for k in keys if k in _REGISTRY]
        if taken:
            raise UniversalTransformerError(f"architecture name/alias already registered: {taken}")
    for k in keys:
        _REGISTRY[k] = spec
    return spec


def get_architecture(name: str) -> ArchSpec:
    spec = _REGISTRY.get(_key(name))
    if spec is None:
        raise UniversalTransformerError(
            f"architecture {name!r} is not registered; registered: {registered_architectures()}")
    return spec


def registered_architectures() -> list:
    return sorted({s.name for s in _REGISTRY.values()})


register_architecture(ArchSpec("llama", _dense_names(False), aliases=("LlamaForCausalLM",)))
register_architecture(ArchSpec("mistral", _dense_names(False), aliases=("MistralForCausalLM",)))
register_architecture(ArchSpec("qwen2", _dense_names(True), aliases=("Qwen2ForCausalLM",),
                               qkv_bias=True, rope_gguf="neox"))
register_architecture(ArchSpec("mixtral", _dense_names(False), aliases=("MixtralForCausalLM",), moe=_MIXTRAL_MOE))


# ------------------------------------------------------------------ config + placement
@dataclass
class ModelConfig:
    arch: str
    vocab: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    ffn: int
    eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    n_experts: int = 0
    top_k: int = 0

    @property
    def head_dim(self) -> int:
        return self.hidden // self.heads

    def validate(self) -> None:
        for f in ("vocab", "hidden", "layers", "heads", "kv_heads", "ffn"):
            if int(getattr(self, f)) <= 0:
                raise UniversalTransformerError(f"config.{f} must be positive, got {getattr(self, f)}")
        if self.hidden % self.heads:
            raise UniversalTransformerError(f"hidden {self.hidden} is not divisible by heads {self.heads}")
        if self.heads % self.kv_heads:
            raise UniversalTransformerError(f"heads {self.heads} is not a multiple of kv_heads {self.kv_heads}")
        if self.head_dim % 2:
            raise UniversalTransformerError("head_dim must be even for RoPE")
        if self.n_experts and not (1 <= self.top_k <= self.n_experts):
            raise UniversalTransformerError(f"top_k {self.top_k} must be in 1..{self.n_experts} experts")


@dataclass
class Placement:
    embed: str
    layers: list
    head: str

    @classmethod
    def uniform(cls, n_layers: int, device: str = "cpu") -> "Placement":
        return cls(device, [device] * n_layers, device)

    @classmethod
    def split(cls, plan: Sequence, *, embed: Optional[str] = None, head: Optional[str] = None) -> "Placement":
        """``plan`` = [(device, n_layers), ...] in layer order."""
        layers = [d for d, n in plan for _ in range(int(n))]
        if not layers:
            raise UniversalTransformerError("placement plan holds no layers")
        return cls(embed or layers[0], layers, head or layers[-1])

    def devices(self) -> list:
        return sorted({self.embed, self.head, *self.layers})


# ------------------------------------------------------------------ packed weights
@dataclass
class PackedTensor:
    """A packed quantized matrix: ``data`` is uint8 ``[out, in/block * block_bytes]``."""

    ggml_type: str
    out_features: int
    in_features: int
    data: torch.Tensor

    def __post_init__(self) -> None:
        if self.ggml_type not in _PACKED:
            raise UniversalTransformerError(f"unsupported packed type {self.ggml_type!r}; supported: {sorted(_PACKED)}")
        block, nbytes = _PACKED[self.ggml_type]
        if self.in_features % block:
            raise UniversalTransformerError(
                f"{self.ggml_type} needs in_features % {block} == 0, got {self.in_features}")
        want = (self.out_features, self.in_features // block * nbytes)
        if self.data.dtype != torch.uint8 or tuple(self.data.shape) != want:
            raise UniversalTransformerError(
                f"{self.ggml_type} data must be uint8 {want}, got {self.data.dtype} {tuple(self.data.shape)}")


def _dequant_rows(ggml_type: str, rows: torch.Tensor, in_features: int) -> torch.Tensor:
    """uint8 ``[r, bytes_per_row]`` -> float32 ``[r, in_features]`` on the same device."""
    r = rows.shape[0]
    if ggml_type == "Q4_K":
        return dequantize_q4_k_blocks(rows.reshape(-1, Q4K_BYTES).contiguous(), torch.float32).reshape(r, in_features)
    if ggml_type == "Q8_0":
        blk = rows.reshape(-1, Q8_0_BYTES).contiguous()
        d = blk[:, 0:2].contiguous().view(torch.float16).to(torch.float32)
        q = blk[:, 2:].view(torch.int8).to(torch.float32)
        return (q * d).reshape(r, in_features)
    raise UniversalTransformerError(f"cannot decode {ggml_type}")


class DenseLinear(nn.Module):
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("weight", weight.to(torch.float32).contiguous())
        self.register_buffer("bias", bias.to(torch.float32).contiguous() if bias is not None else None)
        self.out_features, self.in_features = self.weight.shape

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def packed_nbytes(self) -> int:
        return 0


class PackedLinear(nn.Module):
    """Quantized linear that keeps weights packed and decodes ``ROW_CHUNK`` output rows at a time."""

    def __init__(self, pt: PackedTensor, bias: Optional[torch.Tensor] = None, row_chunk: Optional[int] = None):
        super().__init__()
        self.ggml_type = pt.ggml_type
        self.out_features, self.in_features = pt.out_features, pt.in_features
        self.row_chunk = max(1, int(ROW_CHUNK if row_chunk is None else row_chunk))  # module default read at build time
        self.register_buffer("packed", pt.data.contiguous())
        self.register_buffer("bias", bias.to(torch.float32).contiguous() if bias is not None else None)
        self.max_decoded_rows = 0  # high-water mark of rows ever dequantized at once

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for r0 in range(0, self.out_features, self.row_chunk):
            r1 = min(r0 + self.row_chunk, self.out_features)
            w = _dequant_rows(self.ggml_type, self.packed[r0:r1], self.in_features)
            self.max_decoded_rows = max(self.max_decoded_rows, r1 - r0)
            outs.append(F.linear(x, w))
        y = torch.cat(outs, dim=-1)
        return y + self.bias if self.bias is not None else y

    def packed_nbytes(self) -> int:
        return int(self.packed.numel())


class PackedEmbedding(nn.Module):
    """Embedding table kept packed; only the gathered rows are decoded."""

    def __init__(self, pt: PackedTensor):
        super().__init__()
        self.ggml_type, self.vocab, self.dim = pt.ggml_type, pt.out_features, pt.in_features
        self.register_buffer("packed", pt.data.contiguous())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        rows = _dequant_rows(self.ggml_type, self.packed[flat], self.dim)
        return rows.reshape(*ids.shape, self.dim)

    def as_linear(self) -> PackedLinear:
        return PackedLinear(PackedTensor(self.ggml_type, self.vocab, self.dim, self.packed))

    def packed_nbytes(self) -> int:
        return int(self.packed.numel())


class DenseEmbedding(nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.register_buffer("weight", weight.to(torch.float32).contiguous())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.weight)

    def as_linear(self) -> DenseLinear:
        return DenseLinear(self.weight)

    def packed_nbytes(self) -> int:
        return 0


def _linear(t: Any, bias: Optional[torch.Tensor] = None) -> nn.Module:
    if isinstance(t, PackedTensor):
        return PackedLinear(t, bias)
    if not isinstance(t, torch.Tensor) or t.dim() != 2:
        raise UniversalTransformerError(f"linear weight must be a 2-D tensor or PackedTensor, got {type(t).__name__}")
    return DenseLinear(t, bias)


# ------------------------------------------------------------------ blocks
def _rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def _rope(x: torch.Tensor, theta: float, style: str) -> torch.Tensor:
    """x: [heads, T, hd]. 'neox' rotates (i, i+hd/2); 'norm' rotates adjacent pairs (2i, 2i+1)."""
    _, t, hd = x.shape
    half = hd // 2
    freqs = torch.exp(-math.log(theta) * torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
    ang = torch.outer(torch.arange(t, dtype=torch.float32, device=x.device), freqs)
    cos, sin = torch.cos(ang)[None], torch.sin(ang)[None]
    if style == "neox":
        a, b = x[..., :half], x[..., half:]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    if style == "norm":
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)
    raise UniversalTransformerError(f"unknown rope style {style!r}")


class _FFN(nn.Module):
    def __init__(self, gate: nn.Module, up: nn.Module, down: nn.Module):
        super().__init__()
        self.gate, self.up, self.down = gate, up, down

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(h)) * self.up(h))


class _MoE(nn.Module):
    def __init__(self, router: nn.Module, experts: Sequence[_FFN], top_k: int):
        super().__init__()
        self.router = router
        self.experts = nn.ModuleList(experts)
        self.top_k = top_k
        self.last_routing: Optional[torch.Tensor] = None  # [T, top_k] expert ids from the latest forward

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(self.router(h).to(torch.float32), dim=-1)
        w, idx = torch.topk(probs, self.top_k, dim=-1)
        w = w / w.sum(dim=-1, keepdim=True)
        self.last_routing = idx.detach()
        out = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            rows, slot = torch.where(idx == e)
            if rows.numel() == 0:
                continue
            out.index_add_(0, rows, expert(h[rows]) * w[rows, slot].unsqueeze(-1))
        return out


class _Layer(nn.Module):
    def __init__(self, cfg: ModelConfig, rope_style: str, attn_norm, q, k, v, o, ffn_norm, ffn: nn.Module):
        super().__init__()
        self.cfg, self.rope_style = cfg, rope_style
        self.register_buffer("attn_norm", attn_norm.to(torch.float32))
        self.register_buffer("ffn_norm", ffn_norm.to(torch.float32))
        self.q, self.k, self.v, self.o, self.ffn = q, k, v, o, ffn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c, t = self.cfg, x.shape[0]
        h = _rms(x, self.attn_norm, c.eps)
        q = self.q(h).view(t, c.heads, c.head_dim).transpose(0, 1)
        k = self.k(h).view(t, c.kv_heads, c.head_dim).transpose(0, 1)
        v = self.v(h).view(t, c.kv_heads, c.head_dim).transpose(0, 1)
        q, k = _rope(q, c.rope_theta, self.rope_style), _rope(k, c.rope_theta, self.rope_style)
        rep = c.heads // c.kv_heads
        if rep > 1:
            k, v = k.repeat_interleave(rep, dim=0), v.repeat_interleave(rep, dim=0)
        a = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        x = x + self.o(a.transpose(0, 1).reshape(t, c.hidden))
        return x + self.ffn(_rms(x, self.ffn_norm, c.eps))


# ------------------------------------------------------------------ the model
class UniversalTransformer:
    def __init__(self, cfg: ModelConfig, spec: ArchSpec, rope_style: str, embed: nn.Module, layers: list,
                 final_norm: torch.Tensor, head: nn.Module, placement: Placement):
        cfg.validate()
        if len(layers) != cfg.layers or len(placement.layers) != cfg.layers:
            raise UniversalTransformerError(
                f"placement/layers must both have {cfg.layers} entries "
                f"(layers={len(layers)}, placement={len(placement.layers)})")
        self.cfg, self.spec, self.rope_style, self.placement = cfg, spec, rope_style, placement
        self.embed = embed.to(placement.embed)
        self.layers = [lyr.to(dev) for lyr, dev in zip(layers, placement.layers)]
        self.final_norm = final_norm.to(torch.float32).to(placement.head)
        self.head = head.to(placement.head)
        self.last_transfers = 0

    # -- construction ------------------------------------------------------------------
    @classmethod
    def from_tensors(cls, tensors: Mapping[str, Any], cfg: ModelConfig, *, arch: Optional[str] = None,
                     rope_style: Optional[str] = None, placement: Optional[Placement] = None,
                     container: str = "hf") -> "UniversalTransformer":
        """Build from ``{name: torch.Tensor | PackedTensor}`` using HF or GGUF tensor names."""
        spec = get_architecture(arch or cfg.arch)
        cfg.validate()
        if spec.moe is None and cfg.n_experts:
            raise UniversalTransformerError(f"architecture {spec.name!r} is dense but config has {cfg.n_experts} experts")
        if spec.moe is not None and not cfg.n_experts:
            raise UniversalTransformerError(f"architecture {spec.name!r} is MoE: config needs n_experts and top_k")
        style = rope_style or (spec.rope_gguf if container == "gguf" else spec.rope_hf)
        placement = placement or Placement.uniform(cfg.layers, "cpu")
        slot = 0 if container == "hf" else 1  # which template of each tuple names this container

        def name_of(logical: str, **kw) -> str:
            cands = spec.names[logical] if logical in spec.names else None
            if cands is None:
                raise UniversalTransformerError(f"architecture {spec.name!r} has no tensor named {logical!r}")
            return cands[slot].format(**kw)

        def moe_name(tmpl: tuple, **kw) -> str:
            return tmpl[slot].format(**kw)

        needed = [name_of("embed"), name_of("final_norm")]
        if not cfg.tie_embeddings:
            needed.append(name_of("lm_head"))
        for l in range(cfg.layers):
            needed += [name_of(k, l=l) for k in ("attn_norm", "q", "k", "v", "o", "ffn_norm")]
            if spec.qkv_bias:
                needed += [name_of(k, l=l) for k in ("q_bias", "k_bias", "v_bias")]
            if spec.moe is None:
                needed += [name_of(k, l=l) for k in ("gate", "up", "down")]
            else:
                needed.append(moe_name(spec.moe.router, l=l))
                for e in range(cfg.n_experts):
                    needed += [moe_name(t, l=l, e=e) for t in (spec.moe.gate, spec.moe.up, spec.moe.down)]
        missing = [n for n in needed if n not in tensors]
        if missing:
            raise UniversalTransformerError(f"missing {len(missing)} required tensor(s): {missing[:12]}"
                                            f"{' ...' if len(missing) > 12 else ''}")

        def vec(name: str, size: int) -> torch.Tensor:
            t = tensors[name]
            if not isinstance(t, torch.Tensor) or tuple(t.shape) != (size,):
                raise UniversalTransformerError(f"{name}: expected a float vector of {size}, got {getattr(t, 'shape', type(t))}")
            return t

        def mat(name: str, out: int, inn: int) -> Any:
            t = tensors[name]
            shape = (t.out_features, t.in_features) if isinstance(t, PackedTensor) else tuple(t.shape)
            if shape != (out, inn):
                raise UniversalTransformerError(f"{name}: expected shape {(out, inn)}, got {shape}")
            return t

        c = cfg
        kvd = c.kv_heads * c.head_dim
        emb_t = mat(name_of("embed"), c.vocab, c.hidden)
        embed = PackedEmbedding(emb_t) if isinstance(emb_t, PackedTensor) else DenseEmbedding(emb_t)
        head = embed.as_linear() if cfg.tie_embeddings else _linear(mat(name_of("lm_head"), c.vocab, c.hidden))
        built = []
        for l in range(c.layers):
            def bias(key: str, size: int):
                return vec(name_of(key, l=l), size) if spec.qkv_bias else None
            q = _linear(mat(name_of("q", l=l), c.hidden, c.hidden), bias("q_bias", c.hidden))
            k = _linear(mat(name_of("k", l=l), kvd, c.hidden), bias("k_bias", kvd))
            v = _linear(mat(name_of("v", l=l), kvd, c.hidden), bias("v_bias", kvd))
            o = _linear(mat(name_of("o", l=l), c.hidden, c.hidden))
            if spec.moe is None:
                ffn: nn.Module = _FFN(_linear(mat(name_of("gate", l=l), c.ffn, c.hidden)),
                                      _linear(mat(name_of("up", l=l), c.ffn, c.hidden)),
                                      _linear(mat(name_of("down", l=l), c.hidden, c.ffn)))
            else:
                experts = [_FFN(_linear(mat(moe_name(spec.moe.gate, l=l, e=e), c.ffn, c.hidden)),
                                _linear(mat(moe_name(spec.moe.up, l=l, e=e), c.ffn, c.hidden)),
                                _linear(mat(moe_name(spec.moe.down, l=l, e=e), c.hidden, c.ffn)))
                           for e in range(c.n_experts)]
                ffn = _MoE(_linear(mat(moe_name(spec.moe.router, l=l), c.n_experts, c.hidden)), experts, c.top_k)
            built.append(_Layer(c, style, vec(name_of("attn_norm", l=l), c.hidden), q, k, v, o,
                                vec(name_of("ffn_norm", l=l), c.hidden), ffn))
        return cls(cfg, spec, style, embed, built, vec(name_of("final_norm"), c.hidden), head, placement)

    @classmethod
    def from_source(cls, source: Any, *, arch: Optional[str] = None, placement: Optional[Placement] = None,
                    config: Optional[Mapping[str, Any]] = None) -> "UniversalTransformer":
        """Build from an ATLAS ``TensorSource`` (safetensors, sharded safetensors, GGUF with
        ``packed_quants=True`` for K-quants). GGUF dims follow the GGUF spec (ne0 = input width)."""
        container = "gguf" if source.format_name() == "gguf" else "hf"
        meta = source.metadata() or {}
        infos = {t.name: t for t in source.list_tensors()}
        spec_name, cfg = _config_from_meta(meta, infos, container, arch, config)
        loaded: dict = {}
        for name, info in infos.items():
            loaded[name] = _load_tensor(source, info, container)
        return cls.from_tensors(loaded, cfg, arch=spec_name, container=container, placement=placement)

    # -- inference ---------------------------------------------------------------------
    @torch.no_grad()
    def forward(self, token_ids: Sequence[int]) -> torch.Tensor:
        ids = list(token_ids)
        if not ids:
            raise UniversalTransformerError("token_ids must be non-empty")
        bad = [i for i in ids if not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < self.cfg.vocab]
        if bad:
            raise UniversalTransformerError(f"token ids out of range 0..{self.cfg.vocab - 1}: {bad[:5]}")
        self.last_transfers = 0
        dev = torch.device(self.placement.embed)
        x = self.embed(torch.tensor(ids, dtype=torch.long, device=dev))
        for lyr, ldev in zip(self.layers, self.placement.layers):
            if torch.device(ldev) != x.device:
                x = x.to(ldev)
                self.last_transfers += 1
            x = lyr(x)
        if torch.device(self.placement.head) != x.device:
            x = x.to(self.placement.head)
            self.last_transfers += 1
        return self.head(_rms(x, self.final_norm, self.cfg.eps))

    @torch.no_grad()
    def generate_greedy(self, prompt: Sequence[int], n: int) -> list:
        ids, out = list(prompt), []
        for _ in range(n):
            nxt = int(torch.argmax(self.forward(ids)[-1]).item())
            out.append(nxt)
            ids.append(nxt)
        return out

    def packed_nbytes(self) -> int:
        mods = [self.embed, self.head] + [m for lyr in self.layers for m in lyr.modules()]
        return sum(m.packed_nbytes() for m in mods if hasattr(m, "packed_nbytes"))

    def summary(self) -> dict:
        return {"arch": self.spec.name, "rope": self.rope_style, "layers": self.cfg.layers,
                "moe": bool(self.spec.moe), "placement": {"embed": self.placement.embed,
                                                          "layers": list(self.placement.layers),
                                                          "head": self.placement.head},
                "packed_bytes": self.packed_nbytes()}


# ------------------------------------------------------------------ source loading helpers
def _get(d: Mapping, *keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _config_from_meta(meta: Mapping, infos: Mapping, container: str, arch: Optional[str],
                      overrides: Optional[Mapping]) -> tuple:
    o = dict(overrides or {})
    if container == "gguf":
        a = arch or meta.get("general.architecture")
        if not a:
            raise UniversalTransformerError("GGUF has no general.architecture and no arch was given")
        spec = get_architecture(a)
        p = str(meta.get("general.architecture", a))
        emb = infos.get("token_embd.weight")
        if emb is None:
            raise UniversalTransformerError("GGUF has no token_embd.weight")
        vocab = int(o.get("vocab", emb.shape[1] if len(emb.shape) > 1 else 0))
        heads = int(o.get("heads", _get(meta, f"{p}.attention.head_count", default=0)))
        cfg = ModelConfig(
            arch=spec.name, vocab=vocab, hidden=int(o.get("hidden", _get(meta, f"{p}.embedding_length", default=0))),
            layers=int(o.get("layers", _get(meta, f"{p}.block_count", default=0))), heads=heads,
            kv_heads=int(o.get("kv_heads", _get(meta, f"{p}.attention.head_count_kv", default=heads))),
            ffn=int(o.get("ffn", _get(meta, f"{p}.feed_forward_length", default=0))),
            eps=float(o.get("eps", _get(meta, f"{p}.attention.layer_norm_rms_epsilon", default=1e-5))),
            rope_theta=float(o.get("rope_theta", _get(meta, f"{p}.rope.freq_base", default=10000.0))),
            tie_embeddings=bool(o.get("tie_embeddings", "output.weight" not in infos)),
            n_experts=int(o.get("n_experts", _get(meta, f"{p}.expert_count", default=0))),
            top_k=int(o.get("top_k", _get(meta, f"{p}.expert_used_count", default=0))))
        return spec.name, cfg
    hf = dict(meta.get("config") or {})
    hf.update(o)
    a = arch or hf.get("model_type") or (hf.get("architectures") or [None])[0]
    if not a:
        raise UniversalTransformerError("no model_type in config.json and no arch was given")
    spec = get_architecture(a)
    heads = int(_get(hf, "num_attention_heads", "heads", default=0))
    cfg = ModelConfig(
        arch=spec.name, vocab=int(_get(hf, "vocab_size", "vocab", default=0)),
        hidden=int(_get(hf, "hidden_size", "hidden", default=0)),
        layers=int(_get(hf, "num_hidden_layers", "layers", default=0)), heads=heads,
        kv_heads=int(_get(hf, "num_key_value_heads", "kv_heads", default=heads)),
        ffn=int(_get(hf, "intermediate_size", "ffn", default=0)),
        eps=float(_get(hf, "rms_norm_eps", "eps", default=1e-5)),
        rope_theta=float(_get(hf, "rope_theta", default=10000.0)),
        tie_embeddings=bool(_get(hf, "tie_word_embeddings", "tie_embeddings", default=False)),
        n_experts=int(_get(hf, "num_local_experts", "n_experts", default=0)),
        top_k=int(_get(hf, "num_experts_per_tok", "top_k", default=0)))
    return spec.name, cfg


def _load_tensor(source: Any, info: Any, container: str) -> Any:
    raw = bytes(source.read_tensor_view(info.name))
    shape = tuple(int(d) for d in info.shape)
    if container == "gguf":
        shape = tuple(reversed(shape))  # GGUF dims are ne0-first; torch order is rows..cols
    if info.dtype in _DENSE:
        t = torch.frombuffer(bytearray(raw), dtype=_DENSE[info.dtype])
        return t.reshape(shape).clone()
    if info.dtype in _PACKED:
        if len(shape) != 2:
            raise UniversalTransformerError(f"{info.name}: packed {info.dtype} tensors must be 2-D, got shape {shape}")
        block, nbytes = _PACKED[info.dtype]
        data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape[0], shape[1] // block * nbytes).clone()
        return PackedTensor(info.dtype, shape[0], shape[1], data)
    raise UniversalTransformerError(
        f"{info.name}: dtype {info.dtype!r} is not executable here (supported: {sorted(_DENSE) + sorted(_PACKED)})")


def main(argv: Optional[list] = None) -> int:
    import argparse  # noqa: PLC0415
    from atlas.sources.factory import open_tensor_source  # noqa: PLC0415
    from atlas.sources.gguf_source import GgufTensorSource  # noqa: PLC0415
    ap = argparse.ArgumentParser(description="Run a model with the universal transformer")
    ap.add_argument("model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ids", type=int, nargs="+", default=[1, 12, 34, 56, 78])
    ap.add_argument("--next", type=int, default=8)
    args = ap.parse_args(argv)
    src = GgufTensorSource(args.model, packed_quants=True) if args.model.endswith(".gguf") else open_tensor_source(args.model)
    try:
        cfgp = Placement.uniform(int((src.metadata().get("config") or {}).get("num_hidden_layers", 0)
                                     or src.metadata().get(f"{src.metadata().get('general.architecture', '')}.block_count", 0)),
                                 args.device)
        m = UniversalTransformer.from_source(src, placement=cfgp)
    finally:
        src.close()
    print(m.summary())
    print("greedy:", m.generate_greedy(args.ids, args.next))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
