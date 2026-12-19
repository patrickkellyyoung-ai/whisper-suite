"""Pillar 2 integration: 32-token greedy native decode on the GPU (ATLAS3-080).

A small transformer (embedding, N blocks of RMSNorm + GQA attention + SwiGLU,
final RMSNorm, tied output head) runs entirely on CUDA. Each layer keeps a
KV cache on the device. The prompt is prefilled once, then each new token is
one decode step: the GQA kernel from ATLAS3-049 runs with q_len = 1 over the
cached keys and values.

``reference_generate`` is an independent float64 NumPy decode that recomputes
the full prefix at every step, with no cache. The integration test requires
the GPU greedy tokens to match it.

Run as a script for the smoke check:  python pillar2_integration.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

RUNTIME = os.path.dirname(os.path.abspath(__file__))
WHISPER_ATLAS = os.path.dirname(os.path.dirname(os.path.dirname(RUNTIME)))
for p in (WHISPER_ATLAS, RUNTIME):
    if p not in sys.path:
        sys.path.insert(0, p)

EPS = 1e-6
PASS_TOKEN = "ATLAS3-080-R2 PASS"


# ---- model construction ---------------------------------------------------------

def make_model(seed: int, vocab: int = 64, hidden: int = 32, n_heads: int = 4,
               n_kv: int = 2, ffn: int = 64, n_layers: int = 2) -> dict:
    if n_heads % n_kv:
        raise ValueError("n_heads must be a multiple of n_kv")
    if hidden % n_heads:
        raise ValueError("hidden must be divisible by n_heads")
    rng = np.random.default_rng(seed)
    d = hidden // n_heads
    s = 1.0 / np.sqrt(hidden)
    layers = []
    for _ in range(n_layers):
        layers.append({
            "n1": 1.0 + 0.1 * rng.standard_normal(hidden),
            "n2": 1.0 + 0.1 * rng.standard_normal(hidden),
            "wq": rng.standard_normal((hidden, n_heads * d)) * s,
            "wk": rng.standard_normal((hidden, n_kv * d)) * s,
            "wv": rng.standard_normal((hidden, n_kv * d)) * s,
            "wo": rng.standard_normal((n_heads * d, hidden)) * s,
            "wg": rng.standard_normal((hidden, ffn)) * s,
            "wu": rng.standard_normal((hidden, ffn)) * s,
            "wd": rng.standard_normal((ffn, hidden)) / np.sqrt(ffn),
        })
    return {
        "embed": rng.standard_normal((vocab, hidden)) * 0.5,
        "norm_f": 1.0 + 0.1 * rng.standard_normal(hidden),
        "layers": layers,
        "n_heads": n_heads,
        "n_kv": n_kv,
        "hidden": hidden,
        "vocab": vocab,
    }


# ---- float64 reference (no cache) -----------------------------------------------

def _rms(x, w):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + EPS) * w


def _silu(x):
    return x / (1.0 + np.exp(-x))


def _causal_attn(q, k, v):
    H, S, D = q.shape
    group = H // k.shape[0]
    out = np.zeros_like(q)
    mask = np.triu(np.ones((S, S), dtype=bool), 1)
    for h in range(H):
        kv = h // group
        s = (q[h] @ k[kv].T) / np.sqrt(D)
        s = np.where(mask, -np.inf, s)
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        out[h] = p @ v[kv]
    return out


def reference_logits(model: dict, tokens: list[int]) -> np.ndarray:
    """Logits for the last position, recomputed from the full prefix in float64."""
    H, Hkv = model["n_heads"], model["n_kv"]
    h = model["embed"][np.asarray(tokens)].astype(np.float64)
    S, hidden = h.shape
    d = hidden // H
    for L in model["layers"]:
        xn = _rms(h, L["n1"])
        q = (xn @ L["wq"]).reshape(S, H, d).transpose(1, 0, 2)
        k = (xn @ L["wk"]).reshape(S, Hkv, d).transpose(1, 0, 2)
        v = (xn @ L["wv"]).reshape(S, Hkv, d).transpose(1, 0, 2)
        a = _causal_attn(q, k, v)
        h = h + a.transpose(1, 0, 2).reshape(S, H * d) @ L["wo"]
        xn2 = _rms(h, L["n2"])
        h = h + (_silu(xn2 @ L["wg"]) * (xn2 @ L["wu"])) @ L["wd"]
    last = _rms(h[-1:], model["norm_f"])
    return (last @ model["embed"].T)[0]


def reference_generate(model: dict, prompt: list[int], n_new: int) -> list[int]:
    seq = list(prompt)
    for _ in range(n_new):
        seq.append(int(np.argmax(reference_logits(model, seq))))
    return seq[len(prompt):]


# ---- CUDA decoder with KV cache ----------------------------------------------------------

class NativeDecoder:
    """Greedy decoder that keeps one K and one V cache per layer on the GPU."""

    def __init__(self, model: dict, max_ctx: int, device: str = "cuda:0"):
        import torch  # noqa: PLC0415

        import cuda_gqa_attn as ga  # noqa: PLC0415

        if not torch.cuda.is_available():
            raise RuntimeError("NativeDecoder requires a CUDA device")
        self.torch = torch
        self.ga = ga
        self.m = model
        self.dev = device
        self.H = model["n_heads"]
        self.Hkv = model["n_kv"]
        self.hidden = model["hidden"]
        self.d = self.hidden // self.H
        self.max_ctx = max_ctx
        self.pos = 0
        self.W = [{k: self._t(v) for k, v in L.items()} for L in model["layers"]]
        self.embed = self._t(model["embed"])
        self.norm_f = self._t(model["norm_f"])
        self.kc = [torch.zeros((self.Hkv, max_ctx, self.d), dtype=torch.float32, device=device)
                   for _ in self.W]
        self.vc = [torch.zeros((self.Hkv, max_ctx, self.d), dtype=torch.float32, device=device)
                   for _ in self.W]

    def _t(self, a):
        return self.torch.as_tensor(np.ascontiguousarray(a), dtype=self.torch.float32,
                                    device=self.dev)

    def _rms(self, x, w):
        t = self.torch
        return x * t.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + EPS) * w

    def _forward(self, token_ids: list[int]):
        """Run new tokens through the stack, appending to the cache. Returns last logits."""
        t = self.torch
        n = len(token_ids)
        if self.pos + n > self.max_ctx:
            raise RuntimeError("context window exhausted")
        ids = t.as_tensor(token_ids, dtype=t.long, device=self.dev)
        h = self.embed[ids]
        for li, W in enumerate(self.W):
            xn = self._rms(h, W["n1"])
            q = (xn @ W["wq"]).reshape(n, self.H, self.d).permute(1, 0, 2).contiguous()
            k = (xn @ W["wk"]).reshape(n, self.Hkv, self.d).permute(1, 0, 2)
            v = (xn @ W["wv"]).reshape(n, self.Hkv, self.d).permute(1, 0, 2)
            self.kc[li][:, self.pos:self.pos + n, :] = k
            self.vc[li][:, self.pos:self.pos + n, :] = v
            total = self.pos + n
            kk = self.kc[li][:, :total, :].contiguous()
            vv = self.vc[li][:, :total, :].contiguous()
            # Decode when n == 1 (one query over the cache). Prefill for n > 1.
            a = self.ga.gqa_attention_cuda(q, kk, vv, pos0=self.pos, causal=True)
            h = h + a.permute(1, 0, 2).reshape(n, self.H * self.d) @ W["wo"]
            xn2 = self._rms(h, W["n2"])
            h = h + (t.nn.functional.silu(xn2 @ W["wg"]) * (xn2 @ W["wu"])) @ W["wd"]
        self.pos += n
        last = self._rms(h[-1:], self.norm_f)
        logits = (last @ self.embed.T)[0]
        return logits

    def prefill(self, tokens: list[int]):
        return self._forward(list(tokens))

    def step(self, token: int):
        return self._forward([int(token)])

    def generate(self, prompt: list[int], n_new: int) -> list[int]:
        self.pos = 0
        logits = self.prefill(prompt)
        out = []
        for _ in range(n_new):
            tok = int(logits.argmax().item())
            out.append(tok)
            logits = self.step(tok)
        self.torch.cuda.synchronize()
        return out


DEFAULT_PROMPT = [3, 17, 42, 5]


def run_smoke(n_new: int = 32) -> dict:
    model = make_model(seed=2026)
    dec = NativeDecoder(model, max_ctx=len(DEFAULT_PROMPT) + n_new + 4)
    gpu_tokens = dec.generate(DEFAULT_PROMPT, n_new)
    ref_tokens = reference_generate(model, DEFAULT_PROMPT, n_new)
    return {
        "generated": len(gpu_tokens),
        "tokens": gpu_tokens,
        "reference_tokens": ref_tokens,
        "match": gpu_tokens == ref_tokens,
    }


def main() -> int:
    res = run_smoke(32)
    print(f"generated {res['generated']} tokens on CUDA")
    print("tokens:", res["tokens"])
    print("match reference:", res["match"])
    if res["generated"] == 32 and res["match"]:
        print(PASS_TOKEN)
        return 0
    print("FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
