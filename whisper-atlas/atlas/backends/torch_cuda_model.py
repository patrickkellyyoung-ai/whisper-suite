"""ATLAS-130: Llama/Qwen2 ``TorchCudaModel`` executing from a ``TensorSource``.

Builds the reference Llama-style transformer (RMSNorm + RoPE + GQA + SwiGLU,
the exact architecture of ``scripts/generate_golden_fixtures.py``) directly on
a CUDA device from zero-copy mmap tensor views (ATLAS-128 bridge): F32/F16/
BF16 weights are copied mmap->GPU once at load (zero disk copies), and GGUF
I8/Q8_0 tensors are dequantized on load with their recorded per-tensor scales
(``atlas.q8_scales_json`` in the GGUF metadata).

Forward math mirrors the golden reference module operation-for-operation, so
logits match ``expected_logits_f32.npy`` within atol=1e-4 on CUDA (verified by
``tests/test_torch_cuda_model.py`` through the ATLAS-119 harness; greedy
continuation must equal ``expected_greedy_next_8``).
"""
from __future__ import annotations

import json
import math
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from atlas.backends.torch_bridge import MmapBridge
from atlas.interfaces import TensorSource

_DEFAULTS = {"vocab_size": 256, "hidden_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 4, "num_key_value_heads": 2,
             "intermediate_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 10000.0}


def required_tensors(n_layers: int) -> list[str]:
    req = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
    for i in range(n_layers):
        p = f"model.layers.{i}"
        req += [f"{p}.input_layernorm.weight", f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.k_proj.weight", f"{p}.self_attn.v_proj.weight",
                f"{p}.self_attn.o_proj.weight", f"{p}.post_attention_layernorm.weight",
                f"{p}.mlp.gate_proj.weight", f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight"]
    return req


class _TinyLlama(nn.Module):
    """Layer-for-layer twin of the golden reference architecture (Llama & Qwen2)."""

    def __init__(self, cfg: dict, *, qkv_bias: bool = False):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.d_model // self.n_heads
        self.eps = float(cfg["rms_norm_eps"])
        self.rope_theta = float(cfg["rope_theta"])
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], self.d_model)
        self.layers = nn.ModuleList()
        for _ in range(cfg["num_hidden_layers"]):
            self.layers.append(nn.ModuleDict({
                "input_layernorm": nn.ParameterList([nn.Parameter(torch.ones(self.d_model))]),
                "q_proj": nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=qkv_bias),
                "k_proj": nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=qkv_bias),
                "v_proj": nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=qkv_bias),
                "o_proj": nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False),
                "post_attention_layernorm": nn.ParameterList([nn.Parameter(torch.ones(self.d_model))]),
                "gate_proj": nn.Linear(self.d_model, cfg["intermediate_size"], bias=False),
                "up_proj": nn.Linear(self.d_model, cfg["intermediate_size"], bias=False),
                "down_proj": nn.Linear(cfg["intermediate_size"], self.d_model, bias=False),
            }))
        self.norm = nn.Parameter(torch.ones(self.d_model))
        self.lm_head = nn.Linear(self.d_model, cfg["vocab_size"], bias=False)

    def _rms(self, x, w):
        x_f32 = x.to(torch.float32)
        out = x_f32 * torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * w.to(torch.float32)).to(x.dtype)

    def _rope(self, x, offset: int = 0):
        _, _, t, d = x.shape
        half = d // 2
        freqs = torch.exp(-math.log(self.rope_theta)
                          * torch.arange(0, half, dtype=torch.float32, device=x.device) / half)
        pos = torch.arange(offset, offset + t, dtype=torch.float32, device=x.device)
        ang = torch.outer(pos, freqs)
        cos = torch.cos(ang)[None, None, :, :].to(x.dtype)
        sin = torch.sin(ang)[None, None, :, :].to(x.dtype)
        return torch.cat([x[..., :half] * cos - x[..., half:] * sin,
                          x[..., :half] * sin + x[..., half:] * cos], dim=-1)

    @torch.no_grad()
    def forward(self, idx, past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None):
        b, t = idx.shape
        offset = past_kv[0][0].shape[2] if past_kv else 0
        x = self.embed_tokens(idx)
        n_rep = self.n_heads // self.n_kv_heads
        new_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if past_kv is not None else None
        for i, lyr in enumerate(self.layers):
            h = self._rms(x, lyr["input_layernorm"][0])
            q = self._rope(lyr["q_proj"](h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2), offset=offset)
            k = self._rope(lyr["k_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2), offset=offset)
            v = lyr["v_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if past_kv is not None:
                if i < len(past_kv):
                    pk, pv = past_kv[i]
                    k = torch.cat([pk, k], dim=2)
                    v = torch.cat([pv, v], dim=2)
                new_kv.append((k, v))
            k_attn = k.repeat_interleave(n_rep, dim=1) if n_rep > 1 else k
            v_attn = v.repeat_interleave(n_rep, dim=1) if n_rep > 1 else v
            attn = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=(t > 1 and offset == 0))
            x = x + lyr["o_proj"](attn.transpose(1, 2).contiguous().view(b, t, self.d_model))
            h2 = self._rms(x, lyr["post_attention_layernorm"][0])
            x = x + lyr["down_proj"](F.silu(lyr["gate_proj"](h2)) * lyr["up_proj"](h2))
        logits = self.lm_head(self._rms(x, self.norm))
        if new_kv is not None:
            return logits, new_kv
        return logits


class TorchCudaModel:
    """A Llama/Qwen2-style model built on a CUDA device from a TensorSource."""

    def __init__(self, source: TensorSource, config: dict[str, Any] | None = None,
                 device: str = "cuda:0", dtype: torch.dtype | str | None = None):
        if not torch.cuda.is_available() and str(device).startswith("cuda"):
            raise RuntimeError("TorchCudaModel requires CUDA (torch.cuda.is_available() is False)")
        self.device = torch.device(device)
        cfg = dict(_DEFAULTS)
        # Source-provided config (safetensors config.json) wins over defaults.
        try:
            meta = source.metadata() or {}
        except Exception:
            meta = {}
        src_cfg = meta.get("config") or {}
        for k in _DEFAULTS:
            if k in src_cfg:
                cfg[k] = src_cfg[k]
        for k in ("tie_word_embeddings", "bos_token_id", "eos_token_id", "model_type", "max_position_embeddings"):
            if k in src_cfg:
                cfg[k] = src_cfg[k]
        if config:
            cfg.update(config)
        self.config = cfg
        self._kv_stats_lock = threading.Lock()
        self._kv_requests: dict[int, dict[str, int]] = {}
        self._scales = self._extract_scales(source)
        infos = {t.name: t for t in source.list_tensors()}
        self._has_qkv_bias = "model.layers.0.self_attn.q_proj.bias" in infos
        self._tied_lm_head = "lm_head.weight" not in infos and bool(cfg.get("tie_word_embeddings", False))
        self.dtype = self._resolve_dtype(dtype, infos)
        weights = self._load_weights(source, infos)
        self.module = _TinyLlama(cfg, qkv_bias=self._has_qkv_bias).to(device=self.device, dtype=self.dtype)
        self._copy_weights(weights)

    def _resolve_dtype(self, dtype: torch.dtype | str | None, infos: dict[str, Any]) -> torch.dtype:
        if isinstance(dtype, torch.dtype):
            return dtype
        if dtype == "auto":
            emb = infos.get("model.embed_tokens.weight")
            if emb is not None and emb.dtype == "BF16":
                if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                    return torch.bfloat16
                return torch.float16 if self.device.type == "cuda" else torch.float32
            if emb is not None and emb.dtype == "F16":
                return torch.float16 if self.device.type == "cuda" else torch.float32
        return torch.float32

    # -- loading -------------------------------------------------------------
    @staticmethod
    def _extract_scales(source: TensorSource) -> dict[str, float]:
        try:
            meta = source.metadata() or {}
        except Exception:
            return {}
        raw = meta.get("atlas.q8_scales_json") or meta.get("q8_scales_json")
        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
                return {str(k): float(v) for k, v in parsed.items()}
            except (json.JSONDecodeError, TypeError, ValueError):
                return {}
        return {}

    def _load_weights(self, source: TensorSource, infos: dict[str, Any] | None = None) -> dict[str, torch.Tensor]:
        if infos is None:
            infos = {t.name: t for t in source.list_tensors()}
        req = list(required_tensors(int(self.config["num_hidden_layers"])))
        if self._tied_lm_head:
            req = [n for n in req if n != "lm_head.weight"]
        if self._has_qkv_bias:
            for i in range(int(self.config["num_hidden_layers"])):
                p = f"model.layers.{i}.self_attn"
                req += [f"{p}.q_proj.bias", f"{p}.k_proj.bias", f"{p}.v_proj.bias"]
        missing = [n for n in req if n not in infos]
        if missing:
            raise ValueError(f"TensorSource is missing required tensors: {missing}")
        bridge = MmapBridge()
        weights: dict[str, torch.Tensor] = {}
        try:
            for name in req:
                info = infos[name]
                if source.format_name() == "gguf":
                    from dataclasses import replace as _replace
                    info = _replace(info, shape=tuple(reversed(info.shape)))
                view = bridge.tensor(source, info)  # zero-copy mmap view (CPU)
                if info.dtype == "I8":
                    if name not in self._scales:
                        raise ValueError(f"I8 tensor {name} has no dequant scale in source metadata")
                    tensor = (view.to(torch.float32) * self._scales[name]).to(self.dtype)
                else:
                    tensor = view.to(self.dtype).clone()
                weights[name] = tensor.contiguous().to(self.device)
        finally:
            bridge.close()  # weights are GPU-resident copies now; mmap released
        return weights

    def _copy_weights(self, w: dict[str, torch.Tensor]) -> None:
        m = self.module
        def put(param, tensor):
            if tuple(param.shape) != tuple(tensor.shape):
                raise ValueError(f"shape mismatch: model {tuple(param.shape)} vs source {tuple(tensor.shape)}")
            with torch.no_grad():
                param.copy_(tensor)
        put(m.embed_tokens.weight, w["model.embed_tokens.weight"])
        for i, lyr in enumerate(m.layers):
            p = f"model.layers.{i}"
            put(lyr["input_layernorm"][0], w[f"{p}.input_layernorm.weight"])
            put(lyr["q_proj"].weight, w[f"{p}.self_attn.q_proj.weight"])
            put(lyr["k_proj"].weight, w[f"{p}.self_attn.k_proj.weight"])
            put(lyr["v_proj"].weight, w[f"{p}.self_attn.v_proj.weight"])
            if self._has_qkv_bias:
                put(lyr["q_proj"].bias, w[f"{p}.self_attn.q_proj.bias"])
                put(lyr["k_proj"].bias, w[f"{p}.self_attn.k_proj.bias"])
                put(lyr["v_proj"].bias, w[f"{p}.self_attn.v_proj.bias"])
            put(lyr["o_proj"].weight, w[f"{p}.self_attn.o_proj.weight"])
            put(lyr["post_attention_layernorm"][0], w[f"{p}.post_attention_layernorm.weight"])
            put(lyr["gate_proj"].weight, w[f"{p}.mlp.gate_proj.weight"])
            put(lyr["up_proj"].weight, w[f"{p}.mlp.up_proj.weight"])
            put(lyr["down_proj"].weight, w[f"{p}.mlp.down_proj.weight"])
        put(m.norm, w["model.norm.weight"])
        if self._tied_lm_head:
            m.lm_head.weight = m.embed_tokens.weight
        else:
            put(m.lm_head.weight, w["lm_head.weight"])
        m.eval()

    # -- inference -------------------------------------------------------------
    @torch.no_grad()
    def forward(self, token_ids: list[int]) -> torch.Tensor:
        idx = torch.tensor([list(token_ids)], dtype=torch.long, device=self.device)
        return self.module(idx)[0]  # (seq, vocab) on device

    @torch.no_grad()
    def generate_greedy(self, prompt: list[int], n: int) -> list[int]:
        ids = list(prompt)
        out: list[int] = []
        for _ in range(n):
            logits = self.forward(ids)
            nxt = int(torch.argmax(logits[-1]).item())
            out.append(nxt)
            ids.append(nxt)
        return out

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: list[int],
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop_token_ids: set[int] | None = None,
    ):
        """Fast KV-cached streaming token-id generator."""
        if not prompt or max_tokens <= 0:
            return
        stops = set(stop_token_ids or ())
        eos = self.config.get("eos_token_id")
        if isinstance(eos, int):
            stops.add(eos)
        elif isinstance(eos, list):
            stops.update(int(x) for x in eos)

        idx = torch.tensor([list(prompt)], dtype=torch.long, device=self.device)
        request_id = id(idx)
        logits, past_kv = self.module(idx, past_kv=[])
        self._update_kv_snapshot(request_id, len(prompt), past_kv)
        try:
            for _ in range(max_tokens):
                step_logits = logits[0, -1].to(torch.float32)
                if temperature and temperature > 1e-5:
                    probs = torch.softmax(step_logits / float(temperature), dim=-1)
                    if 0.0 < top_p < 1.0:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cdf = torch.cumsum(sorted_probs, dim=-1)
                        mask = cdf - sorted_probs > top_p
                        sorted_probs[mask] = 0.0
                        sorted_probs = sorted_probs / sorted_probs.sum().clamp_min(1e-12)
                        choice = torch.multinomial(sorted_probs, num_samples=1)
                        nxt = int(sorted_idx[choice].item())
                    else:
                        nxt = int(torch.multinomial(probs, num_samples=1).item())
                else:
                    nxt = int(torch.argmax(step_logits).item())
                if nxt in stops:
                    break
                yield nxt
                next_idx = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                logits, past_kv = self.module(next_idx, past_kv=past_kv)
                self._update_kv_snapshot(request_id, len(prompt) + _ + 1, past_kv)
        finally:
            with self._kv_stats_lock:
                self._kv_requests.pop(request_id, None)

    @staticmethod
    def _kv_bytes(past_kv: Any) -> int:
        if isinstance(past_kv, torch.Tensor):
            return past_kv.numel() * past_kv.element_size()
        if isinstance(past_kv, (tuple, list)):
            return sum(TorchCudaModel._kv_bytes(item) for item in past_kv)
        if isinstance(past_kv, dict):
            return sum(TorchCudaModel._kv_bytes(item) for item in past_kv.values())
        return 0

    def _update_kv_snapshot(self, request_id: int, tokens: int, past_kv: Any) -> None:
        stats = {"allocated_bytes": self._kv_bytes(past_kv), "sequence_tokens": int(tokens)}
        with self._kv_stats_lock:
            self._kv_requests[request_id] = stats

    def kv_cache_snapshot(self) -> dict[str, int | str]:
        """Report actual live KV tensors created by in-flight generation calls."""
        with self._kv_stats_lock:
            requests = list(self._kv_requests.values())
        return {
            "status": "active" if requests else "idle",
            "active_requests": len(requests),
            "allocated_bytes": sum(item["allocated_bytes"] for item in requests),
            "sequence_tokens": max((item["sequence_tokens"] for item in requests), default=0),
            "context_limit": int(self.config.get("max_position_embeddings", 0) or 0),
        }

    @classmethod
    def from_source(cls, source: TensorSource, config: dict[str, Any] | None = None,
                    device: str = "cuda:0", dtype: torch.dtype | str | None = None) -> "TorchCudaModel":
        return cls(source, config=config, device=device, dtype=dtype)
