"""SILICON-108: Qwen & Llama Pure-Silicon synthetic-GGUF end-to-end forward tests.

Builds tiny synthetic GGUF files byte-for-byte (llama-style without
projection biases, qwen2-style with QKV biases), loads them through
the zero-copy reader (SILICON-086), reconstructs transformer weights
(GGUF dims are stored reversed: file dims (in, out) -> torch (out, in)),
runs full prefill + KV-cache greedy generation through the unified
transformer block (SILICON-077), and verifies: metadata/architecture
round-trip, prefill-vs-decode token equivalence, CPU-vs-CUDA logit
parity, determinism, and the live NVRTC bridge.

Run: python tests/silicon/test_silicon_108_dense_e2e.py
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from atlas.silicon.gguf_reader_v2 import GgufReaderV2  # noqa: E402
from atlas.silicon.transformer_block import (  # noqa: E402
    BlockConfig, BlockKVCache, DenseWeights, rms_norm,
    transformer_block_forward,
)

VOCAB, HIDDEN, INTER, HEADS, KV_HEADS, LAYERS = 50, 32, 64, 4, 2, 2


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _meta(arch: str) -> bytes:
    entries = [
        _s("general.architecture") + struct.pack("<I", 8) + _s(arch),
        _s("general.file_type") + struct.pack("<Ii", 4, 15),
        _s(f"{arch}.block_count") + struct.pack("<IQ", 10, LAYERS),
        _s(f"{arch}.context_length") + struct.pack("<II", 4, 512),
        _s(f"{arch}.embedding_length") + struct.pack("<II", 4, HIDDEN),
        _s(f"{arch}.feed_forward_length") + struct.pack("<II", 4, INTER),
        _s(f"{arch}.attention.head_count") + struct.pack("<II", 4, HEADS),
        _s(f"{arch}.attention.head_count_kv") + struct.pack("<II", 4, KV_HEADS),
        _s(f"{arch}.rope.freq_base") + struct.pack("<If", 6, 10000.0),
    ]
    return b"".join(entries), len(entries)


def build_synthetic_gguf(path: Path, arch: str, seed: int) -> dict:
    """Write a tiny GGUF; returns {tensor_name: torch tensor (out,in)}."""
    rng = np.random.default_rng(seed)
    hd = HIDDEN // HEADS

    def mat(rows, cols):
        return (rng.standard_normal((rows, cols)) * 0.2).astype(np.float32)

    tensors: dict = {}
    tensors["token_embd.weight"] = mat(VOCAB, HIDDEN)
    for ly in range(LAYERS):
        p = f"blk.{ly}"
        tensors[f"{p}.attn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        tensors[f"{p}.attn_q.weight"] = mat(HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_k.weight"] = mat(KV_HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_v.weight"] = mat(KV_HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_output.weight"] = mat(HIDDEN, HEADS * hd)
        if arch == "qwen2":
            tensors[f"{p}.attn_q.bias"] = mat(HEADS * hd, 1).reshape(-1)
            tensors[f"{p}.attn_k.bias"] = mat(KV_HEADS * hd, 1).reshape(-1)
            tensors[f"{p}.attn_v.bias"] = mat(KV_HEADS * hd, 1).reshape(-1)
        tensors[f"{p}.ffn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        tensors[f"{p}.ffn_gate.weight"] = mat(INTER, HIDDEN)
        tensors[f"{p}.ffn_up.weight"] = mat(INTER, HIDDEN)
        tensors[f"{p}.ffn_down.weight"] = mat(HIDDEN, INTER)
    tensors["output_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
    tensors["output.weight"] = mat(VOCAB, HIDDEN)

    kv_bytes, kv_count = _meta(arch)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), kv_count) + kv_bytes
    infos = b""
    payloads = b""
    rel = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        # GGUF storage order: dims reversed (ne[0]=in_features contiguous)
        dims = tuple(reversed(arr.shape))
        flat = arr.reshape(-1)  # row-major (out,in) == GGUF ne0-fastest layout
        payload = flat.tobytes()
        infos += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", 0, rel)  # type 0 = F32
        pad = -rel % 32
        payloads += b"\x00" * pad
        rel += pad + len(payload)
        payloads += payload
    head = header + infos
    pad = -len(head) % 32
    path.write_bytes(head + b"\x00" * pad + payloads)
    return tensors


def load_model(path: Path, arch: str):
    reader = GgufReaderV2(path)
    parsed = reader.parse()
    assert parsed.metadata["general.architecture"] == arch
    cfg = BlockConfig(hidden=HIDDEN, n_heads=HEADS, n_kv_heads=KV_HEADS,
                      intermediate=INTER, rope_theta=10000.0)
    layers = []
    for ly in range(LAYERS):
        p = f"blk.{ly}"
        def t(name):
            info = reader.get_tensor(name)
            # file dims are reversed (in, out); torch wants (out, in)
            shape = tuple(reversed(info.dims))
            arr = np.frombuffer(bytes(reader.tensor_view(name)), dtype=np.float32)
            return torch.from_numpy(arr.reshape(shape).copy())
        def bias(name):
            if name not in reader.tensor_names():
                return None
            return t(name).reshape(-1)
        layers.append(DenseWeights(
            attn_norm=t(f"{p}.attn_norm.weight"),
            wq=t(f"{p}.attn_q.weight"), wk=t(f"{p}.attn_k.weight"),
            wv=t(f"{p}.attn_v.weight"), wo=t(f"{p}.attn_output.weight"),
            ffn_norm=t(f"{p}.ffn_norm.weight"),
            gate=t(f"{p}.ffn_gate.weight"), up=t(f"{p}.ffn_up.weight"),
            down=t(f"{p}.ffn_down.weight"),
            q_bias=bias(f"{p}.attn_q.bias"), k_bias=bias(f"{p}.attn_k.bias"),
            v_bias=bias(f"{p}.attn_v.bias")))
    return {
        "cfg": cfg, "layers": layers,
        "embd": torch.from_numpy(np.frombuffer(
            bytes(reader.tensor_view("token_embd.weight")), dtype=np.float32
        ).reshape(VOCAB, HIDDEN).copy()),
        "norm": torch.from_numpy(np.frombuffer(
            bytes(reader.tensor_view("output_norm.weight")), dtype=np.float32).copy()),
        "head": torch.from_numpy(np.frombuffer(
            bytes(reader.tensor_view("output.weight")), dtype=np.float32
        ).reshape(VOCAB, HIDDEN).copy()),
        "reader": reader,
    }


def forward_logits(model, token_ids, device="cpu", caches=None):
    cfg = model["cfg"]
    embd = model["embd"].to(device)
    x = embd[torch.tensor(token_ids, device=device)]
    for ly, w0 in enumerate(model["layers"]):
        w = DenseWeights(*[t.to(device) if isinstance(t, torch.Tensor) else t
                           for t in (w0.attn_norm, w0.wq, w0.wk, w0.wv, w0.wo,
                                     w0.ffn_norm, w0.gate, w0.up, w0.down)],
                         q_bias=None if w0.q_bias is None else w0.q_bias.to(device),
                         k_bias=None if w0.k_bias is None else w0.k_bias.to(device),
                         v_bias=None if w0.v_bias is None else w0.v_bias.to(device))
        kw = {}
        if caches is not None:
            kw["kv_cache"] = caches[ly]
        x = transformer_block_forward(x, w, cfg, **kw)
    x = rms_norm(x, model["norm"].to(device), cfg.eps)
    return x @ model["head"].to(device).T


def greedy_generate(model, prompt, n_new, device="cpu"):
    """Prefill + KV-cache decode; returns generated token ids."""
    caches = [BlockKVCache() for _ in model["layers"]]
    logits = forward_logits(model, prompt, device, caches)
    out = []
    nxt = int(torch.argmax(logits[-1]).item())
    out.append(nxt)
    for _ in range(n_new - 1):
        logits = forward_logits(model, [nxt], device, caches)
        nxt = int(torch.argmax(logits[-1]).item())
        out.append(nxt)
    return out


def test_synthetic_gguf_roundtrip_both_archs():
    with tempfile.TemporaryDirectory() as td:
        for arch, seed in (("llama", 11), ("qwen2", 22)):
            path = Path(td) / f"{arch}.gguf"
            written = build_synthetic_gguf(path, arch, seed)
            model = load_model(path, arch)
            # every written tensor is present through the mmap reader
            assert set(model["reader"].tensor_names()) == set(written)
            embd = model["reader"].tensor_bytes("token_embd.weight")
            assert embd == written["token_embd.weight"].reshape(-1).tobytes()
            model["reader"].close()


def test_prefill_decode_equivalence_and_logits():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "llama.gguf"
        build_synthetic_gguf(path, "llama", 33)
        model = load_model(path, "llama")
        prompt = [1, 5, 9, 2]
        gen_cached = greedy_generate(model, prompt, 6)
        # brute-force recompute equivalence (no cache, full forward each step)
        ids = list(prompt)
        gen_full = []
        for _ in range(6):
            logits = forward_logits(model, ids)
            nxt = int(torch.argmax(logits[-1]).item())
            gen_full.append(nxt)
            ids.append(nxt)
        assert gen_cached == gen_full, (gen_cached, gen_full)
        assert len(gen_cached) == 6 and all(0 <= t < VOCAB for t in gen_cached)
        model["reader"].close()


def test_qwen_biases_affect_output():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "qwen2.gguf"
        build_synthetic_gguf(path, "qwen2", 44)
        model = load_model(path, "qwen2")
        assert model["layers"][0].q_bias is not None
        logits = forward_logits(model, [3, 1, 4])
        assert logits.shape == (3, VOCAB) and torch.isfinite(logits).all()
        # zeroing the biases changes the output (they are really applied)
        saved = [model["layers"][0].q_bias, model["layers"][0].k_bias,
                 model["layers"][0].v_bias]
        model["layers"][0].q_bias = None
        model["layers"][0].k_bias = None
        model["layers"][0].v_bias = None
        logits_nb = forward_logits(model, [3, 1, 4])
        model["layers"][0].q_bias, model["layers"][0].k_bias, model["layers"][0].v_bias = saved
        assert not torch.allclose(logits, logits_nb)
        model["reader"].close()


def test_cpu_cuda_parity():
    import torch as _t
    assert _t.cuda.is_available()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "llama.gguf"
        build_synthetic_gguf(path, "llama", 55)
        model = load_model(path, "llama")
        prompt = [2, 7, 1]
        cpu_gen = greedy_generate(model, prompt, 5, device="cpu")
        gpu_gen = greedy_generate(model, prompt, 5, device="cuda:0")
        assert cpu_gen == gpu_gen, (cpu_gen, gpu_gen)
        model["reader"].close()


def test_determinism_same_file_same_tokens():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "qwen2.gguf"
        build_synthetic_gguf(path, "qwen2", 66)
        m1 = load_model(path, "qwen2")
        g1 = greedy_generate(m1, [4, 2], 5)
        m1["reader"].close()
        m2 = load_model(path, "qwen2")
        g2 = greedy_generate(m2, [4, 2], 5)
        m2["reader"].close()
        assert g1 == g2


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-108 PASS: synthetic-GGUF dense E2E ({len(tests)} tests)")
    print("SILICON108_DENSE_E2E_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
