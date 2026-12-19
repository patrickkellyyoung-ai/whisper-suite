"""Full Qwen-MoE / Pruned-Qwen4 native forward pass runner for Whisper ATLAS v3.0."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class QwenMoEConfig:
    vocab_size: int = 256
    hidden_size: int = 64
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 16
    intermediate_size: int = 128
    num_experts: int = 4
    num_experts_per_tok: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)


def apply_rope(vec: np.ndarray, pos: int, theta: float = 10000.0) -> np.ndarray:
    """Apply rotary position embedding to (num_heads, head_dim)."""
    hd = vec.shape[-1]
    half = hd // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / hd))
    angles = pos * freqs
    cos_a = np.cos(angles)[None, :]
    sin_a = np.sin(angles)[None, :]
    v1 = vec[..., :half]
    v2 = vec[..., half:]
    return np.concatenate([v1 * cos_a - v2 * sin_a, v1 * sin_a + v2 * cos_a], axis=-1)


class QwenMoERunner:
    """Pure NumPy native forward pass runner for Qwen-MoE / Pruned-Qwen4."""

    def __init__(self, cfg: QwenMoEConfig, weights: Optional[Dict[str, np.ndarray]] = None, seed: int = 42) -> None:
        self.cfg = cfg
        self.weights = weights if weights is not None else self._init_random_weights(seed)
        self.kv_cache: List[Tuple[List[np.ndarray], List[np.ndarray]]] = [
            ([], []) for _ in range(cfg.num_layers)
        ]

    def _init_random_weights(self, seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        c = self.cfg
        scale = 0.02
        w: Dict[str, np.ndarray] = {
            "embed_tokens": rng.normal(0, scale, (c.vocab_size, c.hidden_size)).astype(np.float32),
            "norm": np.ones(c.hidden_size, dtype=np.float32),
            "lm_head": rng.normal(0, scale, (c.vocab_size, c.hidden_size)).astype(np.float32),
        }
        q_dim = c.num_heads * c.head_dim
        kv_dim = c.num_kv_heads * c.head_dim
        for i in range(c.num_layers):
            p = f"layers.{i}"
            w[f"{p}.input_layernorm"] = np.ones(c.hidden_size, dtype=np.float32)
            w[f"{p}.post_attention_layernorm"] = np.ones(c.hidden_size, dtype=np.float32)
            w[f"{p}.q_proj"] = rng.normal(0, scale, (q_dim, c.hidden_size)).astype(np.float32)
            w[f"{p}.k_proj"] = rng.normal(0, scale, (kv_dim, c.hidden_size)).astype(np.float32)
            w[f"{p}.v_proj"] = rng.normal(0, scale, (kv_dim, c.hidden_size)).astype(np.float32)
            w[f"{p}.o_proj"] = rng.normal(0, scale, (c.hidden_size, q_dim)).astype(np.float32)
            w[f"{p}.gate"] = rng.normal(0, scale, (c.num_experts, c.hidden_size)).astype(np.float32)
            for e in range(c.num_experts):
                w[f"{p}.experts.{e}.gate_proj"] = rng.normal(0, scale, (c.intermediate_size, c.hidden_size)).astype(np.float32)
                w[f"{p}.experts.{e}.up_proj"] = rng.normal(0, scale, (c.intermediate_size, c.hidden_size)).astype(np.float32)
                w[f"{p}.experts.{e}.down_proj"] = rng.normal(0, scale, (c.hidden_size, c.intermediate_size)).astype(np.float32)
        return w

    def reset_cache(self) -> None:
        self.kv_cache = [([], []) for _ in range(self.cfg.num_layers)]

    def _attention(self, x: np.ndarray, layer_idx: int, pos: int) -> np.ndarray:
        c = self.cfg
        p = f"layers.{layer_idx}"
        q = (self.weights[f"{p}.q_proj"] @ x).reshape(c.num_heads, c.head_dim)
        k = (self.weights[f"{p}.k_proj"] @ x).reshape(c.num_kv_heads, c.head_dim)
        v = (self.weights[f"{p}.v_proj"] @ x).reshape(c.num_kv_heads, c.head_dim)

        q = apply_rope(q, pos, c.rope_theta)
        k = apply_rope(k, pos, c.rope_theta)

        k_list, v_list = self.kv_cache[layer_idx]
        k_list.append(k)
        v_list.append(v)

        k_all = np.stack(k_list, axis=0)  # (seq, kv_heads, head_dim)
        v_all = np.stack(v_list, axis=0)
        rep = c.num_heads // c.num_kv_heads
        if rep > 1:
            k_all = np.repeat(k_all, rep, axis=1)
            v_all = np.repeat(v_all, rep, axis=1)

        scores = np.einsum("hd,shd->hs", q, k_all) / np.sqrt(c.head_dim)
        probs = softmax(scores, axis=-1)
        out = np.einsum("hs,shd->hd", probs, v_all).reshape(-1)
        return self.weights[f"{p}.o_proj"] @ out

    def _moe_ffn(self, x: np.ndarray, layer_idx: int) -> np.ndarray:
        c = self.cfg
        p = f"layers.{layer_idx}"
        router_logits = self.weights[f"{p}.gate"] @ x
        router_probs = softmax(router_logits, axis=-1)
        top_k_idx = np.argsort(router_probs)[-c.num_experts_per_tok:][::-1]
        top_k_weights = router_probs[top_k_idx]
        top_k_weights = top_k_weights / np.sum(top_k_weights)

        out = np.zeros_like(x)
        for weight, exp_idx in zip(top_k_weights, top_k_idx):
            ep = f"{p}.experts.{int(exp_idx)}"
            g = silu(self.weights[f"{ep}.gate_proj"] @ x)
            u = self.weights[f"{ep}.up_proj"] @ x
            d = self.weights[f"{ep}.down_proj"] @ (g * u)
            out += float(weight) * d
        return out

    def forward_token(self, token_id: int, pos: int) -> np.ndarray:
        if not (0 <= token_id < self.cfg.vocab_size):
            raise ValueError(f"token_id {token_id} out of range [0, {self.cfg.vocab_size})")
        h = self.weights["embed_tokens"][token_id].copy()
        for i in range(self.cfg.num_layers):
            p = f"layers.{i}"
            h_norm = rms_norm(h, self.weights[f"{p}.input_layernorm"], self.cfg.rms_norm_eps)
            h = h + self._attention(h_norm, i, pos)
            h_norm2 = rms_norm(h, self.weights[f"{p}.post_attention_layernorm"], self.cfg.rms_norm_eps)
            h = h + self._moe_ffn(h_norm2, i)
        h = rms_norm(h, self.weights["norm"], self.cfg.rms_norm_eps)
        return self.weights["lm_head"] @ h

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 8) -> List[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids must be non-empty")
        self.reset_cache()
        logits = None
        for pos, tid in enumerate(prompt_ids):
            logits = self.forward_token(tid, pos)

        generated: List[int] = []
        pos = len(prompt_ids)
        for _ in range(max_new_tokens):
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)
            logits = self.forward_token(next_tok, pos)
            pos += 1
        return generated
