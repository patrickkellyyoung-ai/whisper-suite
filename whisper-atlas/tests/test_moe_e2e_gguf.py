"""End-to-end MoE on a real GGUF file: greedy parity with a dense reference (ATLAS-380).

Builds a tiny sparse model - 2 layers, 8 experts per layer (top-2 routing),
d_model = ff = 256 - writes it as a genuine GGUF v3 file with the experts stored
Q4_K-packed in llama.cpp's stacked ``blk.N.ffn_{gate,up,down}_exps.weight``
layout, then generates tokens greedily two ways:

  engine   GgufTensorSource(packed_quants=True) -> MoEConfig.from_gguf_metadata
           -> atlas MoERouter -> zero-copy ExpertSlicer views -> ExpertFFN
           decoding the packed Q4_K bytes on the fly (float32).
  dense    every expert dequantized up front by llama.cpp's own gguf-py (an
           independent decoder), an independent numpy softmax/top-k router, and
           plain float64 matmuls. It never opens the GGUF file; it works from
           the generated arrays.

The two must emit identical tokens, and both must equal ``EXPECTED_TOKENS``,
pinned below. Because greedy decoding can flip on a near-tie, the test also
requires a clear top-1 margin at every step and compares logits.

The attention / RMSNorm glue is not the unit under test (the engine and the
reference each have their own float32 / float64 version); the MoE path is:
file layout, config parsing, routing, zero-copy expert slicing and packed Q4_K
execution. "Zero disk copies": the GGUF is the only weight file, its hash is
unchanged by generation, expert views alias the file mapping read-only, and no
file is created beside it.

Run: ``python tests/test_moe_e2e_gguf.py`` (prints the pass token) or
``python -m pytest tests/test_moe_e2e_gguf.py``.
"""

from __future__ import annotations

import atexit
import hashlib
import mmap
import shutil
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas.moe.config import MoEConfig, from_gguf_metadata  # noqa: E402
from atlas.moe.expert_ffn import ExpertFFN  # noqa: E402
from atlas.moe.expert_slice import layers_with_experts, slice_layer  # noqa: E402
from atlas.moe.router import MoERouter  # noqa: E402
from atlas.quant import k_quants  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402
from test_gguf_tokenizer_atlas048 import U32, kv_scalar, kv_str, _s  # noqa: E402  (GGUF KV writers from ATLAS-048)

LLAMA_GGUF_PY = Path(r"C:\Users\Kelly\Desktop\Projects\WhisperAgentPure\app\src\main\cpp\llama.cpp\gguf-py")
F32 = np.float32

# --- the model ------------------------------------------------------------------------
VOCAB, D, FF, N_EXPERT, TOP_K, N_LAYER, N_HEAD = 48, 256, 256, 8, 2, 2, 4
EPS = 1e-5
SEED = 380
PROMPT = [3, 17, 5]
N_NEW = 12
GGML_F32, GGML_Q4_K = 0, 12
Q4K_BYTES = 144
# Pinned greedy continuation of PROMPT (computed by the dense reference at the seed above).
EXPECTED_TOKENS: List[int] = [36, 18, 21, 30, 36, 18, 21, 30, 43, 30, 0, 29]


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


# --- a Q4_K encoder (no quantizer for K-quants exists in the toolchain) -----------------

def quantize_q4_k(w: np.ndarray) -> np.ndarray:
    """Encode float rows (cols a multiple of 256) as Q4_K -> uint8 [n_blocks, 144]. x ~ d*sc*q - dmin*mn."""
    nb = w.size // 256
    x = w.astype(F32).reshape(nb, 8, 32)
    mn = np.maximum(0.0, -x.min(axis=2))
    scale = np.maximum(x.max(axis=2) + mn, 0.0) / 15.0
    d16 = (scale.max(axis=1, keepdims=True) / 63.0).astype(np.float16)
    dm16 = (mn.max(axis=1, keepdims=True) / 63.0).astype(np.float16)
    d, dm = d16.astype(F32), dm16.astype(F32)
    sc = np.clip(np.rint(scale / np.where(d == 0, 1.0, d)), 0, 63).astype(np.uint8)
    mq = np.clip(np.rint(mn / np.where(dm == 0, 1.0, dm)), 0, 63).astype(np.uint8)
    s_eff, m_eff = d * sc.astype(F32), dm * mq.astype(F32)
    q = np.clip(np.rint((x + m_eff[:, :, None]) / np.where(s_eff == 0, 1.0, s_eff)[:, :, None]), 0, 15).astype(np.uint8)
    packed = np.zeros((nb, 12), dtype=np.uint8)  # inverse of ggml get_scale_min_k4
    packed[:, 0:4] = sc[:, 0:4] | ((sc[:, 4:8] >> 4) << 6)
    packed[:, 4:8] = mq[:, 0:4] | ((mq[:, 4:8] >> 4) << 6)
    packed[:, 8:12] = (sc[:, 4:8] & 0xF) | ((mq[:, 4:8] & 0xF) << 4)
    qg = q.reshape(nb, 4, 2, 32)
    out = np.empty((nb, Q4K_BYTES), dtype=np.uint8)
    out[:, 0:2] = d16.view(np.uint8)
    out[:, 2:4] = dm16.view(np.uint8)
    out[:, 4:16] = packed
    out[:, 16:] = (qg[:, :, 0, :] | (qg[:, :, 1, :] << 4)).reshape(nb, 128)
    return out


# --- independent decoder for the dense reference -----------------------------------------

_ORACLE: Dict[str, Any] = {}


def dequant_q4_k_independent(raw: np.ndarray) -> np.ndarray:
    """llama.cpp gguf-py Q4_K decode (independent of atlas); falls back to atlas.quant when absent."""
    if "gguf" not in _ORACLE:
        mod = None
        if LLAMA_GGUF_PY.is_dir():
            sys.path.insert(0, str(LLAMA_GGUF_PY))
            try:
                import gguf  # type: ignore
                import gguf.quants  # noqa: F401
                mod = gguf
            finally:
                sys.path.remove(str(LLAMA_GGUF_PY))
        _ORACLE["gguf"] = mod
    mod = _ORACLE["gguf"]
    if mod is not None:
        return mod.quants.dequantize(raw, mod.GGMLQuantizationType.Q4_K).astype(F32).reshape(-1)
    return k_quants.dequantize(raw.tobytes(), "Q4_K")


# --- model arrays + GGUF file -----------------------------------------------------------------

def build_arrays(seed: int = SEED) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    g = lambda *shape, s=1.0: (rng.standard_normal(shape) * s).astype(F32)  # noqa: E731
    a: Dict[str, Any] = {"embed": g(VOCAB, D, s=1.0), "out_norm": 1.0 + g(D, s=0.1),
                         "output": g(VOCAB, D, s=3.0 / np.sqrt(D))}
    for l in range(N_LAYER):
        a[f"attn_norm{l}"], a[f"ffn_norm{l}"] = 1.0 + g(D, s=0.1), 1.0 + g(D, s=0.1)
        for nm in ("q", "k", "v", "o"):
            a[f"attn_{nm}{l}"] = g(D, D, s=1.0 / np.sqrt(D))
        a[f"router{l}"] = g(N_EXPERT, D, s=2.0 / np.sqrt(D))
        a[f"gate{l}"] = g(N_EXPERT, FF, D, s=1.0 / np.sqrt(D))
        a[f"up{l}"] = g(N_EXPERT, FF, D, s=1.0 / np.sqrt(D))
        a[f"down{l}"] = g(N_EXPERT, D, FF, s=1.0 / np.sqrt(FF))
    return a


def quantize_experts(a: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """Q4_K bytes of every stacked expert tensor, expert-major then row-major (the GGUF payload)."""
    out = {}
    for l in range(N_LAYER):
        for kind in ("gate", "up", "down"):
            w = a[f"{kind}{l}"]
            out[f"{kind}{l}"] = quantize_q4_k(w.reshape(-1, w.shape[-1])).reshape(-1)
    return out


def write_gguf(path: Path, kvs: Sequence[bytes], tensors: Sequence[Tuple[str, Tuple[int, ...], int, bytes]],
               alignment: int = 32) -> None:
    """A real GGUF v3 file: header, KVs, tensor table (ne innermost-first), aligned data."""
    info, blobs, offset = b"", [], 0
    for name, ne, gtype, data in tensors:
        offset += (-offset) % alignment
        info += _s(name) + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
        info += struct.pack("<IQ", gtype, offset)
        blobs.append((offset, data))
        offset += len(data)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + info
    body = bytearray(b"\x00" * (-len(head) % alignment))
    data = bytearray()
    for off, blob in blobs:
        data.extend(b"\x00" * (off - len(data)))
        data.extend(blob)
    path.write_bytes(head + bytes(body) + bytes(data))


def build_gguf(path: Path, a: Dict[str, Any], q: Dict[str, np.ndarray]) -> None:
    kvs = [
        kv_str("general.architecture", "llama"), kv_str("general.name", "atlas-tiny-moe-q4k"),
        kv_scalar("llama.block_count", U32, N_LAYER), kv_scalar("llama.embedding_length", U32, D),
        kv_scalar("llama.feed_forward_length", U32, FF), kv_scalar("llama.attention.head_count", U32, N_HEAD),
        kv_scalar("llama.attention.head_count_kv", U32, N_HEAD), kv_scalar("llama.context_length", U32, 64),
        kv_scalar("llama.expert_count", U32, N_EXPERT), kv_scalar("llama.expert_used_count", U32, TOP_K),
        kv_scalar("llama.attention.layer_norm_rms_epsilon", 6, EPS), kv_scalar("llama.vocab_size", U32, VOCAB),
    ]
    f32 = lambda arr: arr.astype("<f4").tobytes()  # noqa: E731
    t: List[Tuple[str, Tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (D, VOCAB), GGML_F32, f32(a["embed"])),
        ("output_norm.weight", (D,), GGML_F32, f32(a["out_norm"])),
        ("output.weight", (D, VOCAB), GGML_F32, f32(a["output"])),
    ]
    for l in range(N_LAYER):
        t += [(f"blk.{l}.attn_norm.weight", (D,), GGML_F32, f32(a[f"attn_norm{l}"])),
              (f"blk.{l}.ffn_norm.weight", (D,), GGML_F32, f32(a[f"ffn_norm{l}"]))]
        for nm, gg in (("q", "attn_q"), ("k", "attn_k"), ("v", "attn_v"), ("o", "attn_output")):
            t.append((f"blk.{l}.{gg}.weight", (D, D), GGML_F32, f32(a[f"attn_{nm}{l}"])))
        t.append((f"blk.{l}.ffn_gate_inp.weight", (D, N_EXPERT), GGML_F32, f32(a[f"router{l}"])))
        t.append((f"blk.{l}.ffn_gate_exps.weight", (D, FF, N_EXPERT), GGML_Q4_K, q[f"gate{l}"].tobytes()))
        t.append((f"blk.{l}.ffn_up_exps.weight", (D, FF, N_EXPERT), GGML_Q4_K, q[f"up{l}"].tobytes()))
        t.append((f"blk.{l}.ffn_down_exps.weight", (FF, D, N_EXPERT), GGML_Q4_K, q[f"down{l}"].tobytes()))
    write_gguf(path, kvs, t)


# --- the dense reference (float64, independent routing, never touches the GGUF) ------------------

def dense_weights(a: Dict[str, Any], q: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """All experts fully dequantized (llama.cpp's decoder) as float64 [E, out, in]."""
    out = {}
    for l in range(N_LAYER):
        for kind, (rows, cols) in (("gate", (FF, D)), ("up", (FF, D)), ("down", (D, FF))):
            raw = q[f"{kind}{l}"].reshape(N_EXPERT * rows * cols // 256, Q4K_BYTES)
            out[f"{kind}{l}"] = dequant_q4_k_independent(raw).astype(np.float64).reshape(N_EXPERT, rows, cols)
    return out


def _rms64(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + EPS) * w


def _attn64(h: np.ndarray, wq, wk, wv, wo) -> np.ndarray:
    t, hd = h.shape[0], D // N_HEAD
    q, k, v = (h @ w.T for w in (wq, wk, wv))
    q, k, v = (m.reshape(t, N_HEAD, hd).transpose(1, 0, 2) for m in (q, k, v))
    s = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
    s = np.where(np.tril(np.ones((t, t), dtype=bool))[None], s, -np.inf)
    p = np.exp(s - s.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    return (p @ v).transpose(1, 0, 2).reshape(t, D) @ wo.T


def ref_logits(tokens: Sequence[int], a: Dict[str, Any], dw: Dict[str, np.ndarray],
               experts_used: Optional[set] = None) -> np.ndarray:
    x = a["embed"][list(tokens)].astype(np.float64)
    for l in range(N_LAYER):
        f = lambda k: a[k].astype(np.float64)  # noqa: E731
        x = x + _attn64(_rms64(x, f(f"attn_norm{l}")), f(f"attn_q{l}"), f(f"attn_k{l}"), f(f"attn_v{l}"), f(f"attn_o{l}"))
        h = _rms64(x, f(f"ffn_norm{l}"))
        logits = h @ f(f"router{l}").T
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        y = np.zeros_like(h)
        for t in range(h.shape[0]):
            top = np.argsort(-p[t], kind="stable")[:TOP_K]
            w = p[t, top] / p[t, top].sum()                 # Mixtral-style: renormalize over the selected experts
            for e, wt in zip(top, w):
                if experts_used is not None:
                    experts_used.add((l, int(e)))
                hid = silu(dw[f"gate{l}"][e] @ h[t]) * (dw[f"up{l}"][e] @ h[t])
                y[t] += wt * (dw[f"down{l}"][e] @ hid)
        x = x + y
    return _rms64(x[-1], a["out_norm"].astype(np.float64)) @ a["output"].astype(np.float64).T


def ref_generate(a: Dict[str, Any], dw: Dict[str, np.ndarray], n_new: int = N_NEW) -> Tuple[List[int], List[float], set]:
    tokens, margins, used = list(PROMPT), [], set()
    for _ in range(n_new):
        lg = ref_logits(tokens, a, dw, used)
        top2 = np.sort(lg)[-2:]
        margins.append(float(top2[1] - top2[0]))
        tokens.append(int(np.argmax(lg)))
    return tokens[len(PROMPT):], margins, used


# --- the engine under test (GGUF -> router -> zero-copy slices -> packed Q4_K experts) --------------

class GgufMoeEngine:
    def __init__(self, path: Path) -> None:
        self.src = GgufTensorSource(path, packed_quants=True)
        self.cfg: MoEConfig = from_gguf_metadata(self.src.metadata())
        self.router = MoERouter(self.cfg)
        self.slicers = {l: slice_layer(self.src, l, n_experts=self.cfg.num_experts) for l in layers_with_experts(self.src)}
        self.ffn_cache: Dict[Tuple[int, int], ExpertFFN] = {}
        self.expert_calls = 0
        self.experts_used: set = set()

    def f32(self, name: str, shape: Tuple[int, ...]) -> np.ndarray:
        return np.frombuffer(self.src.read_tensor_view(name), dtype="<f4").reshape(shape)

    def ffn(self, layer: int, expert: int) -> ExpertFFN:
        key = (layer, expert)
        if key not in self.ffn_cache:  # built lazily: an expert nobody routes to is never even wrapped
            s = self.slicers[layer]
            self.ffn_cache[key] = ExpertFFN.from_slicers(s["gate"], s["up"], s["down"], expert)
        return self.ffn_cache[key]

    def moe(self, layer: int, h: np.ndarray) -> np.ndarray:
        logits = h @ self.f32(f"blk.{layer}.ffn_gate_inp.weight", (self.cfg.num_experts, D)).T
        idx, wts = self.router(torch.from_numpy(np.ascontiguousarray(logits)))
        idx, wts = idx.numpy(), wts.numpy()
        y = np.zeros_like(h)
        for e in sorted({int(e) for e in idx.reshape(-1)}):  # dispatch: one call per routed expert, tokens grouped
            rows, slot = np.nonzero(idx == e)
            y[rows] += wts[rows, slot][:, None] * self.ffn(layer, e)(h[rows])
            self.expert_calls += 1
            self.experts_used.add((layer, e))
        return y

    def logits(self, tokens: Sequence[int]) -> np.ndarray:
        def rms(x, w):
            return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + F32(EPS)) * w

        x = self.f32("token_embd.weight", (VOCAB, D))[list(tokens)].astype(F32)
        for l in range(N_LAYER):
            h = rms(x, self.f32(f"blk.{l}.attn_norm.weight", (D,)))
            t, hd = h.shape[0], D // N_HEAD
            q, k, v = (h @ self.f32(f"blk.{l}.{n}.weight", (D, D)).T for n in ("attn_q", "attn_k", "attn_v"))
            q, k, v = (m.reshape(t, N_HEAD, hd).transpose(1, 0, 2) for m in (q, k, v))
            s = q @ k.transpose(0, 2, 1) / F32(np.sqrt(hd))
            s = np.where(np.tril(np.ones((t, t), dtype=bool))[None], s, F32(-np.inf))
            p = np.exp(s - s.max(axis=-1, keepdims=True))
            p /= p.sum(axis=-1, keepdims=True)
            x = x + (p @ v).transpose(1, 0, 2).reshape(t, D) @ self.f32(f"blk.{l}.attn_output.weight", (D, D)).T
            x = x + self.moe(l, rms(x, self.f32(f"blk.{l}.ffn_norm.weight", (D,))).astype(F32))
        return rms(x[-1], self.f32("output_norm.weight", (D,))) @ self.f32("output.weight", (VOCAB, D)).T

    def generate(self, prompt: Sequence[int], n_new: int) -> Tuple[List[int], List[np.ndarray]]:
        tokens, all_logits = list(prompt), []
        for _ in range(n_new):
            lg = self.logits(tokens)
            all_logits.append(lg)
            tokens.append(int(np.argmax(lg)))
        return tokens[len(prompt):], all_logits

    def close(self) -> None:
        self.ffn_cache.clear()
        for per_layer in self.slicers.values():
            for sl in per_layer.values():
                sl.release()
        self.src.close()


# --- shared fixture (built once; one GGUF file in one directory) ---------------------------------------

_FX: Dict[str, Any] = {}


def fixture() -> Dict[str, Any]:
    if not _FX:
        tmp = Path(tempfile.mkdtemp(prefix="atlas380_"))
        atexit.register(shutil.rmtree, tmp, ignore_errors=True)  # the generated GGUF never outlives the run
        a = build_arrays()
        q = quantize_experts(a)
        path = tmp / "tiny-moe-q4k.gguf"
        build_gguf(path, a, q)
        _FX.update(dir=tmp, path=path, a=a, q=q, dw=dense_weights(a, q), sha=hashlib.sha256(path.read_bytes()).hexdigest())
        tokens, margins, used = ref_generate(a, _FX["dw"])
        _FX.update(ref_tokens=tokens, ref_margins=margins, ref_used=used)
    return _FX


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- tests ---------------------------------------------------------------------------------------------

def test_the_fixture_is_a_real_gguf_with_8_q4_k_experts_per_layer():
    fx = fixture()
    with GgufTensorSource(fx["path"], packed_quants=True) as src:
        info = {t.name: t for t in src.list_tensors()}
        assert layers_with_experts(src) == [0, 1]
        for l in range(N_LAYER):
            for kind, ne in (("gate", (D, FF, N_EXPERT)), ("up", (D, FF, N_EXPERT)), ("down", (FF, D, N_EXPERT))):
                t = info[f"blk.{l}.ffn_{kind}_exps.weight"]
                assert t.dtype == "Q4_K" and tuple(t.shape) == ne and t.nbytes == N_EXPERT * ne[1] * (ne[0] // 256) * 144
            assert info[f"blk.{l}.ffn_gate_inp.weight"].dtype == "F32"
        cfg = from_gguf_metadata(src.metadata())
        assert (cfg.num_experts, cfg.top_k, cfg.arch) == (N_EXPERT, TOP_K, "llama")
        assert cfg.norm_topk_prob is True and cfg.routing_func == "softmax" and cfg.shared_experts == 0
    assert fx["path"].stat().st_size > 1.7e6  # the experts alone are 1.77 MB: a real file, not a stub


def test_the_test_side_q4_k_encoder_produces_valid_blocks():
    fx = fixture()
    w = fx["a"]["gate0"]                                           # [E, FF, D]
    raw = fx["q"]["gate0"].reshape(-1, Q4K_BYTES)
    deq = dequant_q4_k_independent(raw).reshape(w.shape)
    rel = np.linalg.norm(deq - w) / np.linalg.norm(w)
    assert 0.0 < rel < 0.12, rel                                    # 4-bit quantization noise, not garbage, not lossless
    atlas = k_quants.dequantize(raw.tobytes(), "Q4_K").reshape(w.shape)
    assert np.array_equal(atlas.view(np.uint32), deq.astype(F32).view(np.uint32))  # llama.cpp and atlas decode alike


def test_greedy_tokens_match_the_dense_reference_exactly():
    fx = fixture()
    engine = GgufMoeEngine(fx["path"])
    try:
        tokens, all_logits = engine.generate(PROMPT, N_NEW)
    finally:
        engine.close()
    assert len(tokens) == N_NEW and tokens == fx["ref_tokens"], (tokens, fx["ref_tokens"])
    assert tokens == EXPECTED_TOKENS, f"pinned tokens differ: {tokens}"
    # not a coin-flip: every step has a clear winner, so float32-vs-float64 cannot flip an argmax
    assert min(fx["ref_margins"]) > 5e-3, fx["ref_margins"]
    # and the engine's full logits agree with the float64 reference, step by step
    seq = list(PROMPT)
    for step, lg in enumerate(all_logits):
        ref = ref_logits(seq, fx["a"], fx["dw"])
        assert np.allclose(lg, ref, rtol=2e-3, atol=2e-3), (step, float(np.max(np.abs(lg - ref))))
        seq.append(tokens[step])


def test_routing_is_genuinely_sparse_and_uses_many_experts():
    fx = fixture()
    engine = GgufMoeEngine(fx["path"])
    try:
        engine.generate(PROMPT, N_NEW)
        used, calls = engine.experts_used, engine.expert_calls
        built = len(engine.ffn_cache)
    finally:
        engine.close()
    assert used == fx["ref_used"]                       # engine and reference route to exactly the same (layer, expert) set
    assert len({e for _, e in used}) >= 6               # the router really spreads tokens: no single hot expert
    per_layer = {l: {e for ll, e in used if ll == l} for l in range(N_LAYER)}
    assert all(len(v) >= 4 for v in per_layer.values()), per_layer
    assert built == len(used) <= N_EXPERT * N_LAYER     # experts are wrapped lazily, only when routed to
    # sparsity: with top-2 of 8 each token touches 2 experts per layer, never all 8
    one = GgufMoeEngine(fx["path"])
    try:
        one.logits(PROMPT[:1])
        assert one.expert_calls == N_LAYER * TOP_K      # a single token: exactly top_k expert calls per layer
        assert len(one.ffn_cache) == N_LAYER * TOP_K
    finally:
        one.close()
    assert calls > N_LAYER * TOP_K


def test_the_independent_router_agrees_with_the_atlas_router():
    cfg = MoEConfig(num_experts=N_EXPERT, top_k=TOP_K, norm_topk_prob=True, routing_func="softmax")
    rng = np.random.default_rng(7)
    logits = rng.standard_normal((200, N_EXPERT)).astype(F32) * 2
    idx, wts = MoERouter(cfg)(torch.from_numpy(logits))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    for t in range(logits.shape[0]):
        top = np.argsort(-p[t], kind="stable")[:TOP_K]
        assert idx[t].tolist() == top.tolist()
        assert np.allclose(wts[t].numpy(), p[t, top] / p[t, top].sum(), atol=1e-6)
        assert abs(float(wts[t].sum()) - 1.0) < 1e-6


def test_zero_disk_copies_the_gguf_is_the_only_weight_file_and_stays_unchanged():
    fx = fixture()
    before_listing = sorted(p.name for p in fx["dir"].iterdir())
    assert before_listing == ["tiny-moe-q4k.gguf"]
    engine = GgufMoeEngine(fx["path"])

    def check_views() -> int:
        # In its own scope on purpose: every memoryview local dies on return, so the engine can release the mapping.
        with open(fx["path"], "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as whole:
            checked = 0
            for layer, per_layer in engine.slicers.items():
                for kind, sl in per_layer.items():
                    for e in (0, 3, N_EXPERT - 1):
                        view = sl.view(e)
                        # aliases the file mapping: read-only, not a bytes copy, byte-identical to the file at file_offset
                        assert view.readonly and not isinstance(view.obj, (bytes, bytearray)), (layer, kind, e)
                        start = sl.file_offset(e)
                        assert start is not None and bytes(view) == whole[start:start + sl.expert_nbytes], (layer, kind, e)
                        view.release()
                        checked += 1
        # the weights the experts execute from are such views too, not copies
        data = memoryview(engine.ffn(0, 0).gate.data)
        assert data.readonly and not isinstance(data.obj, (bytes, bytearray))
        data.release()
        return checked

    try:
        engine.generate(PROMPT, 4)
        assert check_views() == N_LAYER * 3 * 3
    finally:
        engine.close()
    assert hashlib.sha256(fx["path"].read_bytes()).hexdigest() == fx["sha"]          # generation did not touch the file
    assert sorted(p.name for p in fx["dir"].iterdir()) == before_listing              # and created nothing beside it


def test_the_engine_releases_the_mapping_so_the_file_can_be_removed():
    path = fixture()["dir"] / "release-check.gguf"
    path.write_bytes(fixture()["path"].read_bytes())  # a scratch twin, deleted below; the fixture itself stays
    try:
        engine = GgufMoeEngine(path)
        engine.logits(PROMPT[:2])
        engine.close()
        path.unlink()  # raises PermissionError on Windows if any view or mapping is still held
        assert not path.exists()
    finally:
        if path.exists():
            path.unlink()
    assert sorted(p.name for p in fixture()["dir"].iterdir()) == ["tiny-moe-q4k.gguf"]


def test_the_comparison_has_power_a_wrong_expert_changes_the_answer():
    fx = fixture()
    engine = GgufMoeEngine(fx["path"])
    try:
        _, engine_logits = engine.generate(PROMPT, 1)
    finally:
        engine.close()
    layer, expert = sorted(fx["ref_used"])[0]
    broken = {k: v.copy() for k, v in fx["dw"].items()}
    other = (expert + 1) % N_EXPERT
    broken[f"down{layer}"][[expert, other]] = broken[f"down{layer}"][[other, expert]]  # swap two experts' output weights
    wrong = ref_logits(PROMPT, fx["a"], broken)
    good = ref_logits(PROMPT, fx["a"], fx["dw"])
    assert np.allclose(engine_logits[0], good, rtol=2e-3, atol=2e-3)
    assert not np.allclose(engine_logits[0], wrong, rtol=2e-3, atol=2e-3)
    assert float(np.max(np.abs(wrong - good))) > 10 * 2e-3


def test_the_pinned_expected_tokens_are_in_vocabulary_and_not_degenerate():
    assert len(EXPECTED_TOKENS) == N_NEW and all(0 <= t < VOCAB for t in EXPECTED_TOKENS)
    assert len(set(EXPECTED_TOKENS)) >= 4  # not one token repeated: a real, varied continuation


# --- runner ---------------------------------------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}")
    print(f"  note: reference tokens {fixture()['ref_tokens']}  min margin {min(fixture()['ref_margins']):.3f}")
    if failed:
        print(f"ATLAS-380 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-380 PASS: {len(tests)}/{len(tests)} MoE end-to-end GGUF tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
