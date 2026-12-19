"""Full Phi-3 / Phi-4 Native Forward Pass Runner (ATLAS3-068-R2).
Implements RMSNorm, RoPE, grouped-query attention with KV cache, and SwiGLU MLP
for Phi-3/Phi-4 architectures without external llama.cpp wrappers.
"""
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class PhiConfig:
    vocab_size: int = 32
    hidden_size: int = 16
    num_layers: int = 2
    num_heads: int = 4
    num_kv_heads: int = 2
    intermediate_size: int = 32
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0


def rms_norm(x: List[float], weight: List[float], eps: float = 1e-5) -> List[float]:
    mean_sq = sum(v * v for v in x) / max(1, len(x))
    inv_std = 1.0 / math.sqrt(mean_sq + eps)
    return [v * inv_std * w for v, w in zip(x, weight)]


def silu(v: float) -> float:
    return v / (1.0 + math.exp(-max(-40.0, min(40.0, v))))


def linear(x: List[float], weight: List[List[float]]) -> List[float]:
    return [sum(xi * wi for xi, wi in zip(x, row)) for row in weight]


def apply_rope(vec: List[float], pos: int, head_dim: int, theta: float = 10000.0) -> List[float]:
    out = list(vec)
    for h_start in range(0, len(vec), head_dim):
        for i in range(0, head_dim, 2):
            freq = 1.0 / (theta ** (i / max(1, head_dim)))
            angle = pos * freq
            c, s = math.cos(angle), math.sin(angle)
            x0, x1 = out[h_start + i], out[h_start + i + 1]
            out[h_start + i] = x0 * c - x1 * s
            out[h_start + i + 1] = x0 * s + x1 * c
    return out


class PhiNativeRunner:
    def __init__(self, config: PhiConfig, weights: Optional[Dict[str, object]] = None):
        self.config = config
        self.head_dim = config.hidden_size // config.num_heads
        self.weights = weights or self._init_deterministic_weights()
        self.kv_cache: List[Tuple[List[List[float]], List[List[float]]]] = [
            ([], []) for _ in range(config.num_layers)
        ]

    def _init_deterministic_weights(self) -> Dict[str, object]:
        h = self.config.hidden_size
        kv_dim = self.config.num_kv_heads * self.head_dim
        inter = self.config.intermediate_size
        v = self.config.vocab_size
        w: Dict[str, object] = {
            "embed": [[((i + j) % 7 - 3) * 0.02 for j in range(h)] for i in range(v)],
            "norm_final": [1.0] * h,
            "lm_head": [[((i * 3 + j) % 5 - 2) * 0.03 for j in range(h)] for i in range(v)],
            "layers": [],
        }
        for _ in range(self.config.num_layers):
            w["layers"].append({
                "norm1": [1.0] * h,
                "norm2": [1.0] * h,
                "wq": [[0.05 if i == j else 0.0 for j in range(h)] for i in range(h)],
                "wk": [[0.05 if i == j else 0.0 for j in range(h)] for i in range(kv_dim)],
                "wv": [[0.05 if i == j else 0.0 for j in range(h)] for i in range(kv_dim)],
                "wo": [[0.05 if i == j else 0.0 for j in range(h)] for i in range(h)],
                "w_gate": [[0.04 if (i % h) == j else 0.0 for j in range(h)] for i in range(inter)],
                "w_up": [[0.04 if (i % h) == j else 0.0 for j in range(h)] for i in range(inter)],
                "w_down": [[0.04 if i == (j % h) else 0.0 for j in range(inter)] for i in range(h)],
            })
        return w

    def reset_cache(self) -> None:
        self.kv_cache = [([], []) for _ in range(self.config.num_layers)]

    def forward_token(self, token_id: int, pos: int) -> List[float]:
        if token_id < 0 or token_id >= self.config.vocab_size:
            raise ValueError(f"token_id {token_id} out of range [0, {self.config.vocab_size})")

        x = list(self.weights["embed"][token_id])
        kv_groups = self.config.num_heads // self.config.num_kv_heads

        for layer_idx, layer in enumerate(self.weights["layers"]):
            h_norm = rms_norm(x, layer["norm1"], self.config.rms_norm_eps)
            q = apply_rope(linear(h_norm, layer["wq"]), pos, self.head_dim, self.config.rope_theta)
            k = apply_rope(linear(h_norm, layer["wk"]), pos, self.head_dim, self.config.rope_theta)
            v = linear(h_norm, layer["wv"])

            k_hist, v_hist = self.kv_cache[layer_idx]
            k_hist.append(k)
            v_hist.append(v)

            attn_out = [0.0] * self.config.hidden_size
            scale = 1.0 / math.sqrt(self.head_dim)
            for head in range(self.config.num_heads):
                kv_head = head // kv_groups
                q_h = q[head * self.head_dim : (head + 1) * self.head_dim]
                scores = []
                for k_step in k_hist:
                    k_h = k_step[kv_head * self.head_dim : (kv_head + 1) * self.head_dim]
                    scores.append(sum(qi * ki for qi, ki in zip(q_h, k_h)) * scale)
                max_s = max(scores)
                exps = [math.exp(s - max_s) for s in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]

                for t_idx, p in enumerate(probs):
                    v_h = v_hist[t_idx][kv_head * self.head_dim : (kv_head + 1) * self.head_dim]
                    for d_i in range(self.head_dim):
                        attn_out[head * self.head_dim + d_i] += p * v_h[d_i]

            proj = linear(attn_out, layer["wo"])
            x = [xi + pi for xi, pi in zip(x, proj)]

            h_norm2 = rms_norm(x, layer["norm2"], self.config.rms_norm_eps)
            gate = [silu(g) for g in linear(h_norm2, layer["w_gate"])]
            up = linear(h_norm2, layer["w_up"])
            mlp_out = linear([g * u for g, u in zip(gate, up)], layer["w_down"])
            x = [xi + mi for xi, mi in zip(x, mlp_out)]

        x = rms_norm(x, self.weights["norm_final"], self.config.rms_norm_eps)
        return linear(x, self.weights["lm_head"])
