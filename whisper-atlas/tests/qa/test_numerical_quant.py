# ATLAS-284: numerical QA gate - quantized Q8_0 & Q4_0 accuracy vs F32.
#
# Runs a NumPy forward pass of the golden tiny Llama (2 layers, hidden 64,
# vocab 256) three ways - F32 weights, Q8_0/i8 fixture weights dequantized
# via atlas.q8_scales_json (ATLAS-050), and in-memory Q4_0 block
# quantization of the F32 weights - and measures max/mean logit error and
# perplexity delta against the F32 baseline on the golden prompt.
#
# Gates (measured values sit ~2x inside these):
#   Q8_0: max logit err < 0.05, mean < 0.01, relative PPL delta < 1%
#   Q4_0: max logit err < 0.50, mean < 0.12, relative PPL delta < 5%
# The forward is self-consistent across precisions, and its F32 greedy
# final token (14) is anchored to fixtures/.../reference_outputs.json.
#
# Run: python tests/qa/test_numerical_quant.py
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"
PROMPT = [1, 12, 34, 56, 78]

# Acceptance thresholds (see measured values printed by the Q8/Q4 suites).
Q8_MAX_LOGIT_ERR = 0.05
Q8_MEAN_LOGIT_ERR = 0.01
Q8_MAX_PPL_REL_DELTA = 0.01
Q4_MAX_LOGIT_ERR = 0.50
Q4_MEAN_LOGIT_ERR = 0.12
Q4_MAX_PPL_REL_DELTA = 0.05


# --------------------------------------------------------------------------
# Weight loading / Q4_0 block quantization
# --------------------------------------------------------------------------
def load_weights(path: Path) -> dict[str, np.ndarray]:
    weights: dict[str, np.ndarray] = {}
    with GgufTensorSource(path) as src:
        for info in src.list_tensors():
            weights[info.name] = src.dequantize_tensor(info.name)
    return weights


def quantize_dequantize_q4_0(weights: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Symmetric per-32-block Q4_0 quantization round-trip (GGML style):
    scale = max|block| / 7, values clipped to [-8, 7]."""
    out = {}
    for name, arr in weights.items():
        flat = arr.reshape(-1).astype(np.float32)
        pad = (-flat.size) % 32
        blocks = np.pad(flat, (0, pad)).reshape(-1, 32)
        scales = np.max(np.abs(blocks), axis=1) / 7.0
        scales[scales == 0] = 1.0
        q = np.clip(np.round(blocks / scales[:, None]), -8, 7)
        dq = (q * scales[:, None]).reshape(-1)
        out[name] = (dq[:-pad] if pad else dq).reshape(arr.shape)
    return out


# --------------------------------------------------------------------------
# NumPy forward pass for the golden tiny Llama
# --------------------------------------------------------------------------
def _rms(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def _rope(x, theta=10000.0):
    seq, _heads, dim = x.shape
    out = x.copy()
    pos = np.arange(seq)[:, None]
    for i in range(dim // 2):
        ang = pos * (theta ** (-2.0 * i / dim))
        cos, sin = np.cos(ang), np.sin(ang)
        a, b = x[:, :, 2 * i].copy(), x[:, :, 2 * i + 1].copy()
        out[:, :, 2 * i] = a * cos - b * sin
        out[:, :, 2 * i + 1] = a * sin + b * cos
    return out


def _silu(x):
    return x / (1.0 + np.exp(-x))


def forward(weights, tokens):
    n_head, n_kv, n_layers = 4, 2, 2
    hidden, head_dim = 64, 16
    toks = np.asarray(tokens)
    seq = len(toks)
    x = weights["model.embed_tokens.weight"][toks].astype(np.float32)
    for li in range(n_layers):
        p = f"model.layers.{li}."
        h = _rms(x, weights[p + "input_layernorm.weight"])
        q = (h @ weights[p + "self_attn.q_proj.weight"].T).reshape(seq, n_head, head_dim)
        k = (h @ weights[p + "self_attn.k_proj.weight"].T).reshape(seq, n_kv, head_dim)
        v = (h @ weights[p + "self_attn.v_proj.weight"].T).reshape(seq, n_kv, head_dim)
        q, k = _rope(q), _rope(k)
        k = np.repeat(k, n_head // n_kv, axis=1)
        v = np.repeat(v, n_head // n_kv, axis=1)
        scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(head_dim)
        mask = np.triu(np.ones((seq, seq), dtype=bool), 1)
        scores = np.where(mask[None], -np.inf, scores)
        scores = scores - scores.max(axis=-1, keepdims=True)
        e = np.exp(scores)
        e = e / e.sum(axis=-1, keepdims=True)
        att = np.einsum("hqk,khd->qhd", e, v).reshape(seq, hidden)
        x = x + att @ weights[p + "self_attn.o_proj.weight"].T
        h2 = _rms(x, weights[p + "post_attention_layernorm.weight"])
        mlp = _silu(h2 @ weights[p + "mlp.gate_proj.weight"].T) * \
            (h2 @ weights[p + "mlp.up_proj.weight"].T)
        x = x + mlp @ weights[p + "mlp.down_proj.weight"].T
    x = _rms(x, weights["model.norm.weight"])
    return x @ weights["lm_head.weight"].T


def perplexity(logits: np.ndarray, tokens) -> tuple[float, float]:
    toks = np.asarray(tokens)
    logp = logits[:-1] - np.logaddexp.reduce(logits[:-1], axis=-1, keepdims=True)
    nll = float(-logp[np.arange(len(toks) - 1), toks[1:]].mean())
    return float(np.exp(nll)), nll


def measure(logits_q, logits_f32, tokens):
    diff = np.abs(logits_q - logits_f32)
    ppl_f, nll_f = perplexity(logits_f32, tokens)
    ppl_q, nll_q = perplexity(logits_q, tokens)
    return {
        "max_logit_err": float(diff.max()),
        "mean_logit_err": float(diff.mean()),
        "ppl_f32": ppl_f,
        "ppl_quant": ppl_q,
        "ppl_rel_delta": abs(ppl_q - ppl_f) / ppl_f,
        "nll_delta": abs(nll_q - nll_f),
    }


# --------------------------------------------------------------------------
def test_fixture_shapes_and_golden_anchor():
    weights = load_weights(FIXTURE / "model_f32.gguf")
    assert len(weights) == 21
    assert weights["model.embed_tokens.weight"].shape == (256, 64)
    logits = forward(weights, PROMPT)
    assert logits.shape == (len(PROMPT), 256)
    # Anchor: the golden reference's first greedy next-token is 14.
    ref = json.loads((FIXTURE / "reference_outputs.json").read_text(encoding="utf-8"))
    assert ref["prompt_ids"] == PROMPT
    greedy_last = int(np.argmax(logits[-1]))
    assert greedy_last == ref["expected_greedy_next_8"][0] == 14, greedy_last


def test_q8_gate_within_thresholds():
    f32 = load_weights(FIXTURE / "model_f32.gguf")
    q8 = load_weights(FIXTURE / "model_q8_0.gguf")
    lf, lq = forward(f32, PROMPT), forward(q8, PROMPT)
    m = measure(lq, lf, PROMPT)
    print(f"  Q8_0: max={m['max_logit_err']:.6f} mean={m['mean_logit_err']:.6f} "
          f"ppl {m['ppl_f32']:.4f}->{m['ppl_quant']:.4f} rel_delta={m['ppl_rel_delta']:.6f}")
    assert m["max_logit_err"] < Q8_MAX_LOGIT_ERR, m
    assert m["mean_logit_err"] < Q8_MEAN_LOGIT_ERR, m
    assert m["ppl_rel_delta"] < Q8_MAX_PPL_REL_DELTA, m
    # Greedy argmax identical at every position for Q8.
    assert np.argmax(lq, axis=-1).tolist() == np.argmax(lf, axis=-1).tolist()


def test_q4_gate_within_thresholds():
    f32 = load_weights(FIXTURE / "model_f32.gguf")
    q4 = quantize_dequantize_q4_0(f32)
    lf, l4 = forward(f32, PROMPT), forward(q4, PROMPT)
    m = measure(l4, lf, PROMPT)
    print(f"  Q4_0: max={m['max_logit_err']:.6f} mean={m['mean_logit_err']:.6f} "
          f"ppl {m['ppl_f32']:.4f}->{m['ppl_quant']:.4f} rel_delta={m['ppl_rel_delta']:.6f}")
    assert m["max_logit_err"] < Q4_MAX_LOGIT_ERR, m
    assert m["mean_logit_err"] < Q4_MEAN_LOGIT_ERR, m
    assert m["ppl_rel_delta"] < Q4_MAX_PPL_REL_DELTA, m
    # The Q4 round trip must actually lose information (not a no-op copy).
    assert m["max_logit_err"] > 0.05, m


test_fixture_shapes_and_golden_anchor()
test_q8_gate_within_thresholds()
test_q4_gate_within_thresholds()

print("ATLAS-284 PASS: Q8_0 and Q4_0 logit/perplexity errors vs F32 within QA thresholds (golden-anchored)")
print("ATLAS284_NUMERICAL_QUANT_OK")
