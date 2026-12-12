"""Generate the golden Q4_K GGUF fixture for ATLAS-383.

Builds a seeded tiny Llama (hidden 256 so that every projection row is a whole
number of Q4_K super-blocks), converts it the way llama.cpp's
``convert_hf_to_gguf.py`` does (llama.cpp tensor names, q/k rows permuted for
interleaved RoPE, 2-D matrices in Q4_K, norms in F32), and writes

    fixtures/golden_llama_q4k/model_q4_k.gguf
    fixtures/golden_llama_q4k/reference_outputs.json

The reference logits come from an INDEPENDENT float64 implementation in this
file (plain HF-style Llama math: half-split RoPE, explicit softmax attention)
run on weights decoded by gguf-py's Q4_K dequantizer and un-permuted back to HF
layout - sharing no code with ``atlas.backends.universal_transformer``.

Usage:  python scripts/gen_golden_q4k.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
LLAMA = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp")
sys.path.insert(0, str(LLAMA / "gguf-py"))

from gguf import GGMLQuantizationType as Q  # noqa: E402
from gguf import GGUFWriter  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from atlas.quant.q4k_encode import BLOCK_BYTES, QK_K, quantize_q4_k  # noqa: E402

OUT = ROOT / "fixtures" / "golden_llama_q4k"
CFG = dict(vocab=256, hidden=256, layers=2, heads=8, kv_heads=4, ffn=512, eps=1e-5, theta=10000.0)
PROMPT = [1, 12, 34, 56, 78]
SEED = 20261212


def permute(w: np.ndarray, n_head: int) -> np.ndarray:
    """llama.cpp convert_hf_to_gguf LlamaModel.permute (half-split -> interleaved RoPE rows)."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def unpermute(w: np.ndarray, n_head: int) -> np.ndarray:
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def hf_weights() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    h, f, v = CFG["hidden"], CFG["ffn"], CFG["vocab"]
    hd = h // CFG["heads"]
    kvd = CFG["kv_heads"] * hd

    def m(rows, cols):
        return rng.normal(0.0, 0.04, size=(rows, cols)).astype(np.float32)

    def nrm():
        return (1.0 + 0.1 * rng.normal(size=h)).astype(np.float32)

    w = {"model.embed_tokens.weight": m(v, h)}
    for l in range(CFG["layers"]):
        p = f"model.layers.{l}"
        w[f"{p}.input_layernorm.weight"] = nrm()
        w[f"{p}.self_attn.q_proj.weight"] = m(h, h)
        w[f"{p}.self_attn.k_proj.weight"] = m(kvd, h)
        w[f"{p}.self_attn.v_proj.weight"] = m(kvd, h)
        w[f"{p}.self_attn.o_proj.weight"] = m(h, h)
        w[f"{p}.post_attention_layernorm.weight"] = nrm()
        w[f"{p}.mlp.gate_proj.weight"] = m(f, h)
        w[f"{p}.mlp.up_proj.weight"] = m(f, h)
        w[f"{p}.mlp.down_proj.weight"] = m(h, f)
    w["model.norm.weight"] = nrm()
    w["lm_head.weight"] = m(v, h)
    return w


def gguf_name(hf: str) -> str:
    table = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight",
             "lm_head.weight": "output.weight"}
    if hf in table:
        return table[hf]
    parts = hf.split(".")  # model.layers.L.<...>
    l, rest = parts[2], ".".join(parts[3:])
    sub = {"input_layernorm.weight": "attn_norm.weight", "self_attn.q_proj.weight": "attn_q.weight",
           "self_attn.k_proj.weight": "attn_k.weight", "self_attn.v_proj.weight": "attn_v.weight",
           "self_attn.o_proj.weight": "attn_output.weight", "post_attention_layernorm.weight": "ffn_norm.weight",
           "mlp.gate_proj.weight": "ffn_gate.weight", "mlp.up_proj.weight": "ffn_up.weight",
           "mlp.down_proj.weight": "ffn_down.weight"}[rest]
    return f"blk.{l}.{sub}"


# ----------------------------------------------------------------- independent reference
def reference_forward(w: dict[str, np.ndarray], ids: list[int]) -> np.ndarray:
    """Plain float64 HF-style Llama forward. Returns logits [T, vocab]."""
    f64 = {k: v.astype(np.float64) for k, v in w.items()}
    H, nh, nkv = CFG["hidden"], CFG["heads"], CFG["kv_heads"]
    hd = H // nh
    T = len(ids)

    def rms(x, g):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + CFG["eps"]) * g

    pos = np.arange(T)[:, None]
    inv = CFG["theta"] ** (-np.arange(0, hd // 2) / (hd // 2))
    ang = pos * inv[None, :]
    cos, sin = np.cos(ang), np.sin(ang)

    def rope(x):  # x [T, heads, hd], half-split
        a, b = x[..., : hd // 2], x[..., hd // 2:]
        return np.concatenate([a * cos[:, None] - b * sin[:, None], a * sin[:, None] + b * cos[:, None]], -1)

    x = f64["model.embed_tokens.weight"][ids]
    mask = np.triu(np.full((T, T), -np.inf), 1)
    for l in range(CFG["layers"]):
        p = f"model.layers.{l}"
        h = rms(x, f64[f"{p}.input_layernorm.weight"])
        q = rope((h @ f64[f"{p}.self_attn.q_proj.weight"].T).reshape(T, nh, hd))
        k = rope((h @ f64[f"{p}.self_attn.k_proj.weight"].T).reshape(T, nkv, hd))
        v = (h @ f64[f"{p}.self_attn.v_proj.weight"].T).reshape(T, nkv, hd)
        out = np.zeros((T, nh, hd))
        for head in range(nh):
            kv = head // (nh // nkv)
            s = q[:, head] @ k[:, kv].T / math.sqrt(hd) + mask
            s = np.exp(s - s.max(-1, keepdims=True))
            s /= s.sum(-1, keepdims=True)
            out[:, head] = s @ v[:, kv]
        x = x + out.reshape(T, H) @ f64[f"{p}.self_attn.o_proj.weight"].T
        h2 = rms(x, f64[f"{p}.post_attention_layernorm.weight"])
        g = h2 @ f64[f"{p}.mlp.gate_proj.weight"].T
        u = h2 @ f64[f"{p}.mlp.up_proj.weight"].T
        x = x + (g / (1.0 + np.exp(-g)) * u) @ f64[f"{p}.mlp.down_proj.weight"].T
    return rms(x, f64["model.norm.weight"]) @ f64["lm_head.weight"].T


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    w = hf_weights()
    nh, nkv = CFG["heads"], CFG["kv_heads"]

    path = OUT / "model_q4_k.gguf"
    writer = GGUFWriter(str(path), "llama")
    writer.add_name("atlas-golden-llama-q4k")
    writer.add_context_length(256)
    writer.add_embedding_length(CFG["hidden"])
    writer.add_block_count(CFG["layers"])
    writer.add_feed_forward_length(CFG["ffn"])
    writer.add_head_count(nh)
    writer.add_head_count_kv(nkv)
    writer.add_layer_norm_rms_eps(CFG["eps"])
    writer.add_rope_freq_base(CFG["theta"])
    writer.add_file_type(12)  # LLAMA_FTYPE_MOSTLY_Q4_K_M-ish marker

    dequant_hf: dict[str, np.ndarray] = {}
    for name, arr in w.items():
        gname = gguf_name(name)
        if arr.ndim == 1:
            writer.add_tensor(gname, arr.astype(np.float32))
            dequant_hf[name] = arr
            continue
        mat = arr
        if name.endswith("q_proj.weight"):
            mat = permute(arr, nh)
        elif name.endswith("k_proj.weight"):
            mat = permute(arr, nkv)
        rows, cols = mat.shape
        assert cols % QK_K == 0, (name, cols)
        packed = quantize_q4_k(mat).reshape(rows, cols // QK_K * BLOCK_BYTES)
        # gguf-py takes the BYTE shape (rows, bytes_per_row) and derives the element dims itself
        writer.add_tensor(gname, packed, raw_dtype=Q.Q4_K)
        deq = dequantize(packed.reshape(-1, BLOCK_BYTES), Q.Q4_K).reshape(rows, cols).astype(np.float32)
        if name.endswith("q_proj.weight"):
            deq = unpermute(deq, nh)
        elif name.endswith("k_proj.weight"):
            deq = unpermute(deq, nkv)
        dequant_hf[name] = deq
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    logits = reference_forward(dequant_hf, PROMPT)
    f32_logits = reference_forward(w, PROMPT)
    ids = list(PROMPT)
    greedy = []
    for _ in range(8):
        nxt = int(np.argmax(reference_forward(dequant_hf, ids)[-1]))
        greedy.append(nxt)
        ids.append(nxt)
    cos = float(np.dot(logits[-1], f32_logits[-1]) / (np.linalg.norm(logits[-1]) * np.linalg.norm(f32_logits[-1])))
    ref = {
        "config": CFG,
        "prompt_ids": PROMPT,
        "expected_greedy_next_8": greedy,
        "logits_shape": list(logits.shape),
        "logits": [[float(f"{v:.9g}") for v in row] for row in logits],
        "last_token_top5_ids": [int(i) for i in np.argsort(-logits[-1])[:5]],
        "f32_original_last_logits_top1": int(np.argmax(f32_logits[-1])),
        "cosine_q4k_vs_f32_last_logits": cos,
        "model_q4_k_gguf_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "oracle": "float64 numpy HF-style Llama on gguf-py Q4_K-decoded, un-permuted weights",
    }
    (OUT / "reference_outputs.json").write_text(json.dumps(ref, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path} ({path.stat().st_size} bytes); cosine vs f32 = {cos:.4f}; greedy={greedy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
