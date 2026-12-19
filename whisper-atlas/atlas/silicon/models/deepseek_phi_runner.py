"""Architecture-aware Pure-Silicon layer runner for DeepSeek and Phi GGUFs.

This module exposes useful independently executable layer kernels rather than
claiming a whole-model loader can interpret every variant. DeepSeek-V2/V3
MLA and routed layers use the repository's DeepSeek implementation. Phi-3/4
dense layers use a validated QKV/MLP projection map with causal attention.
Weights may be loaded by ``GgufTensorSource`` and passed without llama.cpp.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as F

from atlas.arch.deepseek2 import DeepSeekV2Config, DeepSeekV2LitePlugin
from atlas.sources.gguf_source import GgufTensorSource


class DeepSeekPhiRunnerError(ValueError):
    """Invalid architecture or tensor shape for a DeepSeek/Phi layer."""


@dataclass(frozen=True)
class PhiLayerConfig:
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_dim: int | None = None

    def validate(self) -> None:
        if min(self.hidden_size, self.intermediate_size, self.num_attention_heads,
               self.num_key_value_heads) <= 0:
            raise DeepSeekPhiRunnerError("Phi dimensions must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise DeepSeekPhiRunnerError("hidden size must divide evenly into query heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise DeepSeekPhiRunnerError("query head count must divide evenly into KV heads")
        head_dim = self.hidden_size // self.num_attention_heads
        rotary = head_dim if self.rope_dim is None else self.rope_dim
        if rotary <= 0 or rotary > head_dim or rotary % 2:
            raise DeepSeekPhiRunnerError("rope_dim must be positive, even, and no larger than head_dim")
        if self.rms_norm_eps <= 0 or self.rope_theta <= 0:
            raise DeepSeekPhiRunnerError("RMS epsilon and RoPE theta must be positive")


def _require_matrix(tensors: Mapping[str, torch.Tensor], name: str,
                    shape: tuple[int, int]) -> torch.Tensor:
    value = tensors.get(name)
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
        raise DeepSeekPhiRunnerError(f"{name} must be a tensor of shape {shape}")
    return value


class DeepSeekV2LayerRunner:
    """Execute DeepSeek-V2/V3 MLA + dense/MoE FFN layers for hidden states.

    This matches the layer-plugin contract: input and output are ``[tokens,H]``
    floating tensors; token embedding, final norm, and LM head remain with the
    caller's model shell.
    """

    def __init__(self, config: DeepSeekV2Config, tensors: Mapping[str, torch.Tensor],
                 *, device: str | torch.device = "cpu", layer: int | None = None) -> None:
        self.config = config
        self.device = torch.device(device)
        if layer is not None and (type(layer) is not int or not 0 <= layer < config.n_layers):
            raise ValueError("layer must be in [0, config.n_layers)")
        self.layer = layer
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise DeepSeekPhiRunnerError(f"requested {self.device} but CUDA is unavailable")
        moved = {name: tensor.to(self.device) for name, tensor in tensors.items()
                 if isinstance(tensor, torch.Tensor)}
        self.plugin = DeepSeekV2LitePlugin(config, moved)

    @classmethod
    def from_gguf(cls, path: str | Path, *, layer: int,
                  device: str | torch.device = "cpu") -> "DeepSeekV2LayerRunner":
        """Load a single F32/F16 DeepSeek-V2/V3 layer from a GGUF mmap source."""
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        with GgufTensorSource(path, packed_quants=True) as source:
            meta = source.metadata()
            arch = str(meta.get("general.architecture", "")).lower()
            if arch not in {"deepseek2", "deepseek3", "deepseek_v2", "deepseek_v3"}:
                raise DeepSeekPhiRunnerError(f"GGUF architecture {arch!r} is not DeepSeek-V2/V3")
            prefix = str(meta.get("general.architecture"))
            hidden = int(meta.get(f"{prefix}.embedding_length", 0))
            n_layers = int(meta.get(f"{prefix}.block_count", 0))
            experts = int(meta.get(f"{prefix}.expert_count", 0))
            config = DeepSeekV2Config(
                hidden_size=hidden,
                kv_lora_rank=int(meta.get(f"{prefix}.attention.kv_lora_rank", 0)),
                n_heads=int(meta.get(f"{prefix}.attention.head_count", 0)),
                head_dim=int(meta.get(f"{prefix}.attention.key_length", 0)),
                n_layers=n_layers,
                first_k_dense_replace=int(meta.get(f"{prefix}.expert_feed_forward_length", 0)),
                n_experts=experts,
                top_k=int(meta.get(f"{prefix}.expert_used_count", 0)),
                rms_norm_eps=float(meta.get(f"{prefix}.attention.layer_norm_rms_epsilon", 1e-5)),
            )
            if config.head_dim <= 0:
                config.head_dim = max(1, hidden // max(1, config.n_heads))
            names = [info.name for info in source.list_tensors()
                     if info.name.startswith(f"blk.{layer}.")]
            tensors = {}
            for name in names:
                array = source.dequantize_tensor(name)
                if array.ndim == 2:
                    array = array.T.copy()
                elif array.ndim == 3:
                    array = array.transpose(2, 1, 0).copy()
                key = name
                tensors[key] = torch.from_numpy(array.copy())
        return cls(config, tensors, device=device, layer=layer)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_floating_point():
            raise TypeError("hidden_states must be a floating-point tensor")
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != self.config.hidden_size:
            raise ValueError(f"hidden_states must have shape [tokens,{self.config.hidden_size}]")
        if hidden_states.device != self.device:
            raise ValueError(f"hidden_states must be on {self.device}")
        if not torch.isfinite(hidden_states).all():
            raise ValueError("hidden_states must be finite")
        if self.layer is None:
            return self.plugin.forward(hidden_states.to(torch.float32))
        return self.plugin.forward_layer(self.layer, hidden_states.to(torch.float32))


class PhiDenseLayerRunner:
    """Run one Phi-3/4-style dense decoder layer from explicit GGUF tensor names.

    Tensor map names are ``attn_norm``, ``q``, ``k``, ``v``, ``o``,
    ``ffn_norm``, ``gate``, ``up``, ``down`` and optional ``q_bias``/``k_bias``/
    ``v_bias``. Weights use Torch linear layout ``[out,in]``. The partial RoPE
    width is configurable for Phi variants that rotate only part of each head.
    """

    def __init__(self, config: PhiLayerConfig, tensors: Mapping[str, torch.Tensor],
                 *, device: str | torch.device = "cpu") -> None:
        config.validate()
        self.config, self.device = config, torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise DeepSeekPhiRunnerError(f"requested {self.device} but CUDA is unavailable")
        h, d, kvd, ff = (config.hidden_size, config.hidden_size // config.num_attention_heads,
                         config.hidden_size // config.num_attention_heads * config.num_key_value_heads,
                         config.intermediate_size)
        expected = {"attn_norm": (h,), "q": (h, h), "k": (kvd, h), "v": (kvd, h),
                    "o": (h, h), "ffn_norm": (h,), "gate": (ff, h),
                    "up": (ff, h), "down": (h, ff)}
        self.weights = {}
        for name, shape in expected.items():
            value = tensors.get(name)
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                raise DeepSeekPhiRunnerError(f"{name} must have shape {shape}")
            if not torch.isfinite(value).all():
                raise DeepSeekPhiRunnerError(f"{name} contains non-finite values")
            self.weights[name] = value.to(self.device, dtype=torch.float32).contiguous()
        for name, size in (("q_bias", h), ("k_bias", kvd), ("v_bias", kvd)):
            value = tensors.get(name)
            if value is not None:
                if not isinstance(value, torch.Tensor) or tuple(value.shape) != (size,):
                    raise DeepSeekPhiRunnerError(f"{name} must have shape {(size,)}")
                self.weights[name] = value.to(self.device, dtype=torch.float32).contiguous()
        self.head_dim = d
        self.rotary_dim = d if config.rope_dim is None else config.rope_dim

    @classmethod
    def from_gguf(cls, path: str | Path, layer: int, *,
                  device: str | torch.device = "cpu") -> "PhiDenseLayerRunner":
        """Load one float/Q8_0 Phi GGUF layer into the native layer runner.

        GGUF matrix dimensions are stored input-first, so matrix payloads are
        transposed to Torch's output-first linear layout. Unsupported packed
        formats fail with the source's explicit unsupported-dtype diagnostic.
        """
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0:
            raise ValueError("layer must be a nonnegative integer")
        with GgufTensorSource(path, packed_quants=True) as source:
            meta = source.metadata()
            arch = str(meta.get("general.architecture", "")).lower()
            if arch not in {"phi3", "phi4"}:
                raise DeepSeekPhiRunnerError(f"GGUF architecture {arch!r} is not Phi-3/4")
            heads = int(meta.get(f"{arch}.attention.head_count", 0))
            kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", heads))
            hidden = int(meta.get(f"{arch}.embedding_length", 0))
            ff = int(meta.get(f"{arch}.feed_forward_length", 0))
            eps = float(meta.get(f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
            theta = float(meta.get(f"{arch}.rope.freq_base", 10000.0))
            rope_dim = int(meta.get(f"{arch}.rope.dimension_count", 0)) or None
            cfg = PhiLayerConfig(hidden, ff, heads, kv_heads, eps, theta, rope_dim)
            source_names = {
                "attn_norm": f"blk.{layer}.attn_norm.weight",
                "q": f"blk.{layer}.attn_q.weight", "k": f"blk.{layer}.attn_k.weight",
                "v": f"blk.{layer}.attn_v.weight", "o": f"blk.{layer}.attn_output.weight",
                "ffn_norm": f"blk.{layer}.ffn_norm.weight",
                "gate": f"blk.{layer}.ffn_gate.weight", "up": f"blk.{layer}.ffn_up.weight",
                "down": f"blk.{layer}.ffn_down.weight",
                "q_bias": f"blk.{layer}.attn_q.bias", "k_bias": f"blk.{layer}.attn_k.bias",
                "v_bias": f"blk.{layer}.attn_v.bias",
            }
            present = {info.name for info in source.list_tensors()}
            tensors = {}
            for key, name in source_names.items():
                if name not in present:
                    if key.endswith("_bias"):
                        continue
                    raise DeepSeekPhiRunnerError(f"Phi GGUF is missing layer tensor {name}")
                import numpy as np
                array = np.asarray(source.dequantize_tensor(name), dtype=np.float32)
                if array.ndim == 2:
                    array = array.T.copy()
                tensors[key] = torch.from_numpy(array.copy())
        return cls(cfg, tensors, device=device)

    def _rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        rotary = self.rotary_dim
        half = rotary // 2
        inv = self.config.rope_theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
        pos = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=torch.float32)
        phase = pos[:, None] * inv[None, :]
        cos, sin = phase.cos()[None], phase.sin()[None]
        a, b = x[..., :half], x[..., half:rotary]
        rotated = torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)
        return torch.cat((rotated, x[..., rotary:]), dim=-1)

    @torch.no_grad()
    def forward(self, hidden_states: torch.Tensor, *, position_offset: int = 0) -> torch.Tensor:
        c = self.config
        if not isinstance(hidden_states, torch.Tensor) or not hidden_states.is_floating_point():
            raise TypeError("hidden_states must be a floating-point tensor")
        if hidden_states.ndim != 2 or hidden_states.shape[-1] != c.hidden_size:
            raise ValueError(f"hidden_states must have shape [tokens,{c.hidden_size}]")
        if hidden_states.device != self.device:
            raise ValueError(f"hidden_states must be on {self.device}")
        if hidden_states.shape[0] == 0:
            raise ValueError("hidden_states must contain at least one token")
        if type(position_offset) is not int or position_offset < 0:
            raise ValueError("position_offset must be a nonnegative integer")
        w = self.weights
        x = hidden_states.to(torch.float32)
        h = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + c.rms_norm_eps) * w["attn_norm"]
        q = F.linear(h, w["q"], w.get("q_bias")).view(-1, c.num_attention_heads, self.head_dim).transpose(0, 1)
        k = F.linear(h, w["k"], w.get("k_bias")).view(-1, c.num_key_value_heads, self.head_dim).transpose(0, 1)
        v = F.linear(h, w["v"], w.get("v_bias")).view(-1, c.num_key_value_heads, self.head_dim).transpose(0, 1)
        q, k = self._rope(q, position_offset), self._rope(k, position_offset)
        repeats = c.num_attention_heads // c.num_key_value_heads
        if repeats > 1:
            k, v = k.repeat_interleave(repeats, 0), v.repeat_interleave(repeats, 0)
        attn = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        x = x + F.linear(attn.transpose(0, 1).reshape(-1, c.hidden_size), w["o"])
        h = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + c.rms_norm_eps) * w["ffn_norm"]
        mlp = F.linear(F.silu(F.linear(h, w["gate"])) * F.linear(h, w["up"]), w["down"])
        return x + mlp


def dispatch_layer(architecture: str, *, config: object, tensors: Mapping[str, torch.Tensor],
                   device: str | torch.device = "cpu"):
    """Build the matching architecture-specific layer runner."""
    key = str(architecture).strip().lower().replace("_", "-")
    if key in {"deepseek-v2", "deepseek-v3", "deepseek2", "deepseek3"}:
        if not isinstance(config, DeepSeekV2Config):
            raise DeepSeekPhiRunnerError("DeepSeek dispatch requires DeepSeekV2Config")
        return DeepSeekV2LayerRunner(config, tensors, device=device)
    if key in {"phi-3", "phi3", "phi-4", "phi4"}:
        if not isinstance(config, PhiLayerConfig):
            raise DeepSeekPhiRunnerError("Phi dispatch requires PhiLayerConfig")
        return PhiDenseLayerRunner(config, tensors, device=device)
    raise DeepSeekPhiRunnerError(f"unsupported architecture {architecture!r}")


def main() -> int:
    """Small executable numerical smoke of the Phi dense projection path."""
    torch.manual_seed(940)
    cfg = PhiLayerConfig(hidden_size=16, intermediate_size=24,
                         num_attention_heads=4, num_key_value_heads=2)
    h, kvd, ff = 16, 8, 24
    tensors = {"attn_norm": torch.ones(h), "q": torch.randn(h, h) * 0.05,
               "k": torch.randn(kvd, h) * 0.05, "v": torch.randn(kvd, h) * 0.05,
               "o": torch.randn(h, h) * 0.05, "ffn_norm": torch.ones(h),
               "gate": torch.randn(ff, h) * 0.05, "up": torch.randn(ff, h) * 0.05,
               "down": torch.randn(h, ff) * 0.05}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    layer = dispatch_layer("phi3", config=cfg, tensors=tensors, device=device)
    x = torch.randn(3, h, device=device)
    y = layer.forward(x)
    if y.shape != x.shape or not torch.isfinite(y).all():
        raise RuntimeError("Phi dense layer smoke failed")
    print(f"DEEPSEEK_PHI_READY arch=phi3 device={device} shape={tuple(y.shape)}")
    print("SILICON-094 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
