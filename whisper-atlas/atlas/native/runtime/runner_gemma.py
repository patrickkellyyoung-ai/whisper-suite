import math
from dataclasses import dataclass


@dataclass
class GemmaConfig:
    vocab_size: int = 32
    hidden_size: int = 16
    intermediate_size: int = 32
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    attn_logit_softcapping: float = 50.0
    final_logit_softcapping: float = 30.0


def rmsnorm_gemma(x: list[float], weight: list[float], eps: float = 1e-6) -> list[float]:
    ms = sum(v * v for v in x) / max(1, len(x))
    inv_rms = 1.0 / math.sqrt(ms + eps)
    return [x[i] * inv_rms * (1.0 + weight[i]) for i in range(len(x))]


def gelu_tanh(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def softcap(x: float, cap: float) -> float:
    if cap <= 0.0:
        return x
    return cap * math.tanh(x / cap)


def apply_rope(vec: list[float], pos: int, theta: float = 10000.0) -> list[float]:
    out = list(vec)
    half = len(vec) // 2
    for i in range(half):
        freq = 1.0 / (theta ** ((2.0 * i) / max(1, len(vec))))
        ang = pos * freq
        c, s = math.cos(ang), math.sin(ang)
        x0, x1 = vec[i], vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x0 * s + x1 * c
    return out


def matvec(w: list[list[float]], x: list[float]) -> list[float]:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in w]


class GemmaNativeRunner:
    """Native Gemma-2 / Gemma-3 forward pass runner (zero llama.cpp dependency)."""

    def __init__(self, config: GemmaConfig):
        self.cfg = config
        h = config.hidden_size
        inter = config.intermediate_size
        v = config.vocab_size
        kv_dim = config.num_key_value_heads * config.head_dim
        q_dim = config.num_attention_heads * config.head_dim

        # Deterministic initialized weights for standalone execution
        self.embed = [[0.02 * (((i + j) % 5) - 2) for j in range(h)] for i in range(v)]
        self.norm_w = [0.0 for _ in range(h)]
        self.lm_head = [[0.02 * (((i * 3 + j) % 5) - 2) for j in range(h)] for i in range(v)]

        self.layers = []
        for _ in range(config.num_hidden_layers):
            self.layers.append({
                "wq": [[0.03 if i == j else 0.0 for j in range(h)] for i in range(q_dim)],
                "wk": [[0.03 if i == j else 0.0 for j in range(h)] for i in range(kv_dim)],
                "wv": [[0.03 if i == j else 0.0 for j in range(h)] for i in range(kv_dim)],
                "wo": [[0.03 if i == j else 0.0 for j in range(q_dim)] for i in range(h)],
                "w_gate": [[0.02 if i % h == j else 0.0 for j in range(h)] for i in range(inter)],
                "w_up": [[0.02 if i % h == j else 0.0 for j in range(h)] for i in range(inter)],
                "w_down": [[0.02 if j % h == i else 0.0 for j in range(inter)] for i in range(h)],
            })
        self.kv_cache: list[tuple[list[list[float]], list[list[float]]]] = [
            ([], []) for _ in range(config.num_hidden_layers)
        ]

    def reset_cache(self) -> None:
        self.kv_cache = [([], []) for _ in range(self.cfg.num_hidden_layers)]

    def forward_token(self, token_id: int, pos: int) -> list[float]:
        if not (0 <= token_id < self.cfg.vocab_size):
            raise ValueError(f"token_id {token_id} out of range")
        h = self.cfg.hidden_size
        x = [v * math.sqrt(h) for v in self.embed[token_id]]

        n_heads = self.cfg.num_attention_heads
        n_kv = self.cfg.num_key_value_heads
        hd = self.cfg.head_dim
        kv_groups = n_heads // n_kv

        for li, layer in enumerate(self.layers):
            xn = rmsnorm_gemma(x, self.norm_w, self.cfg.rms_norm_eps)
            q = matvec(layer["wq"], xn)
            k = matvec(layer["wk"], xn)
            v = matvec(layer["wv"], xn)

            # RoPE per head
            q_rope = []
            for head in range(n_heads):
                q_rope.extend(apply_rope(q[head * hd : (head + 1) * hd], pos, self.cfg.rope_theta))
            k_rope = []
            for kv_h in range(n_kv):
                k_rope.extend(apply_rope(k[kv_h * hd : (kv_h + 1) * hd], pos, self.cfg.rope_theta))

            k_hist, v_hist = self.kv_cache[li]
            k_hist.append(k_rope)
            v_hist.append(v)

            attn_out = [0.0] * (n_heads * hd)
            scale = 1.0 / math.sqrt(hd)
            for head in range(n_heads):
                kv_h = head // kv_groups
                qh = q_rope[head * hd : (head + 1) * hd]
                scores = []
                for t in range(len(k_hist)):
                    kh = k_hist[t][kv_h * hd : (kv_h + 1) * hd]
                    raw_s = sum(qh[d] * kh[d] for d in range(hd)) * scale
                    scores.append(softcap(raw_s, self.cfg.attn_logit_softcapping))
                max_s = max(scores)
                exps = [math.exp(s - max_s) for s in scores]
                denom = sum(exps)
                probs = [e / denom for e in exps]
                for t, p in enumerate(probs):
                    vh = v_hist[t][kv_h * hd : (kv_h + 1) * hd]
                    for d in range(hd):
                        attn_out[head * hd + d] += p * vh[d]

            x = [x[i] + matvec(layer["wo"], attn_out)[i] for i in range(h)]

            # GeGLU MLP
            xm = rmsnorm_gemma(x, self.norm_w, self.cfg.rms_norm_eps)
            gate = matvec(layer["w_gate"], xm)
            up = matvec(layer["w_up"], xm)
            fused = [gelu_tanh(gate[i]) * up[i] for i in range(len(gate))]
            mlp_out = matvec(layer["w_down"], fused)
            x = [x[i] + mlp_out[i] for i in range(h)]

        xf = rmsnorm_gemma(x, self.norm_w, self.cfg.rms_norm_eps)
        raw_logits = matvec(self.lm_head, xf)
        return [softcap(l, self.cfg.final_logit_softcapping) for l in raw_logits]
