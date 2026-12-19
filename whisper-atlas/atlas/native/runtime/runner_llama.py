from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class LlamaConfig:
    vocab_size: int = 128
    hidden_size: int = 32
    intermediate_size: int = 64
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-5
    rope_theta: float = 500000.0


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def apply_rope(x: np.ndarray, pos: int, theta: float = 500000.0) -> np.ndarray:
    """Apply Rotary Position Embedding to [num_heads, head_dim]."""
    num_heads, head_dim = x.shape
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(0, half, dtype=np.float32) * 2.0 / head_dim))
    angles = pos * freqs
    cos = np.cos(angles)[None, :]
    sin = np.sin(angles)[None, :]
    x1 = x[:, :half]
    x2 = x[:, half:]
    out = np.empty_like(x)
    out[:, :half] = x1 * cos - x2 * sin
    out[:, half:] = x1 * sin + x2 * cos
    return out


class KVCache:
    def __init__(self, num_layers: int):
        self.k: List[List[np.ndarray]] = [[] for _ in range(num_layers)]
        self.v: List[List[np.ndarray]] = [[] for _ in range(num_layers)]

    def append(self, layer_idx: int, k_vec: np.ndarray, v_vec: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self.k[layer_idx].append(k_vec)
        self.v[layer_idx].append(v_vec)
        return np.stack(self.k[layer_idx], axis=0), np.stack(self.v[layer_idx], axis=0)


class LlamaRunner:
    """Native Llama-3 / Mistral forward pass runner with GQA, RoPE, SwiGLU, and KV-cache."""

    def __init__(self, config: LlamaConfig, seed: int = 42):
        self.config = config
        self.head_dim = config.hidden_size // config.num_attention_heads
        rng = np.random.default_rng(seed)
        scale = 0.05

        self.tok_embeddings = rng.normal(0, scale, (config.vocab_size, config.hidden_size)).astype(np.float32)
        self.norm_weight = np.ones((config.hidden_size,), dtype=np.float32)
        self.lm_head = rng.normal(0, scale, (config.vocab_size, config.hidden_size)).astype(np.float32)

        kv_dim = config.num_key_value_heads * self.head_dim
        self.layers: List[Dict[str, np.ndarray]] = []
        for _ in range(config.num_hidden_layers):
            self.layers.append({
                "attn_norm": np.ones((config.hidden_size,), dtype=np.float32),
                "wq": rng.normal(0, scale, (config.hidden_size, config.hidden_size)).astype(np.float32),
                "wk": rng.normal(0, scale, (kv_dim, config.hidden_size)).astype(np.float32),
                "wv": rng.normal(0, scale, (kv_dim, config.hidden_size)).astype(np.float32),
                "wo": rng.normal(0, scale, (config.hidden_size, config.hidden_size)).astype(np.float32),
                "ffn_norm": np.ones((config.hidden_size,), dtype=np.float32),
                "w_gate": rng.normal(0, scale, (config.intermediate_size, config.hidden_size)).astype(np.float32),
                "w_up": rng.normal(0, scale, (config.intermediate_size, config.hidden_size)).astype(np.float32),
                "w_down": rng.normal(0, scale, (config.hidden_size, config.intermediate_size)).astype(np.float32),
            })

    def forward_step(self, token_id: int, pos: int, kv_cache: KVCache) -> np.ndarray:
        cfg = self.config
        x = self.tok_embeddings[token_id].copy()
        n_rep = cfg.num_attention_heads // cfg.num_key_value_heads

        for l_idx, layer in enumerate(self.layers):
            h = rms_norm(x, layer["attn_norm"], cfg.rms_norm_eps)
            q = (layer["wq"] @ h).reshape(cfg.num_attention_heads, self.head_dim)
            k = (layer["wk"] @ h).reshape(cfg.num_key_value_heads, self.head_dim)
            v = (layer["wv"] @ h).reshape(cfg.num_key_value_heads, self.head_dim)

            q = apply_rope(q, pos, cfg.rope_theta)
            k = apply_rope(k, pos, cfg.rope_theta)

            k_all, v_all = kv_cache.append(l_idx, k, v)  # [seq_len, kv_heads, head_dim]
            k_rep = np.repeat(k_all, n_rep, axis=1)
            v_rep = np.repeat(v_all, n_rep, axis=1)

            # Attention per head
            attn_out = np.zeros((cfg.num_attention_heads, self.head_dim), dtype=np.float32)
            inv_sqrt_d = 1.0 / np.sqrt(float(self.head_dim))
            for h_idx in range(cfg.num_attention_heads):
                scores = (k_rep[:, h_idx, :] @ q[h_idx]) * inv_sqrt_d
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs /= np.sum(probs)
                attn_out[h_idx] = probs @ v_rep[:, h_idx, :]

            x = x + (layer["wo"] @ attn_out.reshape(-1))

            # SwiGLU FFN
            h_ffn = rms_norm(x, layer["ffn_norm"], cfg.rms_norm_eps)
            gate = silu(layer["w_gate"] @ h_ffn)
            up = layer["w_up"] @ h_ffn
            x = x + (layer["w_down"] @ (gate * up))

        x = rms_norm(x, self.norm_weight, cfg.rms_norm_eps)
        return self.lm_head @ x

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 4) -> List[int]:
        if not prompt_ids:
            raise ValueError("prompt_ids cannot be empty")
        kv = KVCache(self.config.num_hidden_layers)
        logits: Optional[np.ndarray] = None
        for pos, tid in enumerate(prompt_ids):
            logits = self.forward_step(tid, pos, kv)

        generated: List[int] = []
        pos = len(prompt_ids)
        for _ in range(max_new_tokens):
            assert logits is not None
            next_tok = int(np.argmax(logits))
            generated.append(next_tok)
            logits = self.forward_step(next_tok, pos, kv)
            pos += 1
        return generated


def main() -> None:
    cfg = LlamaConfig()
    runner = LlamaRunner(cfg, seed=123)
    out_tokens = runner.generate([1, 5, 9], max_new_tokens=4)
    assert len(out_tokens) == 4
    assert all(0 <= t < cfg.vocab_size for t in out_tokens)
    print(f"ATLAS3-064-R2_LLAMA_RUNNER_PASS tokens={out_tokens}")


if __name__ == "__main__":
    main()
