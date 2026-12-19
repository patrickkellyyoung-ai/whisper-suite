"""SILICON-109: Gemma-4 & Qwen4 MoE Pure-Silicon synthetic-GGUF forward tests.

Builds tiny MoE GGUF files byte-for-byte (stacked expert tensors:
``ffn_gate_exps``/``ffn_up_exps`` [E, inter, hidden] and
``ffn_down_exps`` [E, hidden, inter], router ``ffn_gate_inp``),
loads them through the zero-copy reader, reconstructs MoEWeights
(GGUF dims reversed -> torch (E, out, in)), and runs end-to-end
forward + KV-cache greedy generation through the unified block's
MoE path for both ``gemma4`` and ``qwen4moe`` architectures.

Run: python tests/silicon/test_silicon_109_moe_e2e.py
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
    BlockConfig, BlockKVCache, ExpertWeights, MoEWeights, rms_norm,
    transformer_block_forward,
)

VOCAB, HIDDEN, INTER, HEADS, KV_HEADS, LAYERS, EXPERTS, TOPK = 48, 32, 48, 4, 2, 2, 4, 2


def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_moe_gguf(path: Path, arch: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    hd = HIDDEN // HEADS

    def mat(*shape):
        return (rng.standard_normal(shape) * 0.2).astype(np.float32)

    tensors: dict = {}
    tensors["token_embd.weight"] = mat(VOCAB, HIDDEN)
    for ly in range(LAYERS):
        p = f"blk.{ly}"
        tensors[f"{p}.attn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        tensors[f"{p}.attn_q.weight"] = mat(HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_k.weight"] = mat(KV_HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_v.weight"] = mat(KV_HEADS * hd, HIDDEN)
        tensors[f"{p}.attn_output.weight"] = mat(HIDDEN, HEADS * hd)
        tensors[f"{p}.ffn_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
        tensors[f"{p}.ffn_gate_inp.weight"] = mat(EXPERTS, HIDDEN)
        tensors[f"{p}.ffn_gate_exps.weight"] = mat(EXPERTS, INTER, HIDDEN)
        tensors[f"{p}.ffn_up_exps.weight"] = mat(EXPERTS, INTER, HIDDEN)
        tensors[f"{p}.ffn_down_exps.weight"] = mat(EXPERTS, HIDDEN, INTER)
    tensors["output_norm.weight"] = np.ones(HIDDEN, dtype=np.float32)
    tensors["output.weight"] = mat(VOCAB, HIDDEN)

    kv_entries = [
        _s("general.architecture") + struct.pack("<I", 8) + _s(arch),
        _s("general.file_type") + struct.pack("<Ii", 4, 15),
        _s(f"{arch}.block_count") + struct.pack("<IQ", 10, LAYERS),
        _s(f"{arch}.context_length") + struct.pack("<II", 4, 512),
        _s(f"{arch}.embedding_length") + struct.pack("<II", 4, HIDDEN),
        _s(f"{arch}.feed_forward_length") + struct.pack("<II", 4, INTER),
        _s(f"{arch}.attention.head_count") + struct.pack("<II", 4, HEADS),
        _s(f"{arch}.attention.head_count_kv") + struct.pack("<II", 4, KV_HEADS),
        _s(f"{arch}.expert_count") + struct.pack("<II", 4, EXPERTS),
        _s(f"{arch}.expert_used_count") + struct.pack("<II", 4, TOPK),
        _s(f"{arch}.rope.freq_base") + struct.pack("<If", 6, 10000.0),
    ]
    kv = b"".join(kv_entries)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv_entries)) + kv
    infos = b""
    payloads = b""
    rel = 0
    for name in sorted(tensors):
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        dims = tuple(reversed(arr.shape))  # GGUF ne[0] is fastest/contiguous
        payload = arr.reshape(-1).tobytes()
        infos += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<IQ", 0, rel)
        pad = -rel % 32
        payloads += b"\x00" * pad
        rel += pad + len(payload)
        payloads += payload
    head = header + infos
    pad = -len(head) % 32
    path.write_bytes(head + b"\x00" * pad + payloads)
    return tensors


def load_moe_model(path: Path, arch: str):
    reader = GgufReaderV2(path)
    parsed = reader.parse()
    assert parsed.metadata["general.architecture"] == arch
    assert parsed.metadata[f"{arch}.expert_count"] == EXPERTS
    assert parsed.metadata[f"{arch}.expert_used_count"] == TOPK
    cfg = BlockConfig(hidden=HIDDEN, n_heads=HEADS, n_kv_heads=KV_HEADS,
                      intermediate=INTER, n_experts=EXPERTS, top_k=TOPK)

    def t(name):
        info = reader.get_tensor(name)
        shape = tuple(reversed(info.dims))
        arr = np.frombuffer(bytes(reader.tensor_view(name)), dtype=np.float32)
        return torch.from_numpy(arr.reshape(shape).copy())

    layers = []
    for ly in range(LAYERS):
        p = f"blk.{ly}"
        experts = []
        gate_stack = t(f"{p}.ffn_gate_exps.weight")   # [E, inter, hidden]
        up_stack = t(f"{p}.ffn_up_exps.weight")
        down_stack = t(f"{p}.ffn_down_exps.weight")   # [E, hidden, inter]
        assert gate_stack.shape == (EXPERTS, INTER, HIDDEN), gate_stack.shape
        assert down_stack.shape == (EXPERTS, HIDDEN, INTER), down_stack.shape
        for e in range(EXPERTS):
            experts.append(ExpertWeights(gate_stack[e].clone(),
                                         up_stack[e].clone(),
                                         down_stack[e].clone()))
        layers.append(MoEWeights(
            attn_norm=t(f"{p}.attn_norm.weight"),
            wq=t(f"{p}.attn_q.weight"), wk=t(f"{p}.attn_k.weight"),
            wv=t(f"{p}.attn_v.weight"), wo=t(f"{p}.attn_output.weight"),
            ffn_norm=t(f"{p}.ffn_norm.weight"),
            router=t(f"{p}.ffn_gate_inp.weight"),
            experts=experts))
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


def _on_device(w, device):
    m = MoEWeights(
        attn_norm=w.attn_norm.to(device), wq=w.wq.to(device), wk=w.wk.to(device),
        wv=w.wv.to(device), wo=w.wo.to(device), ffn_norm=w.ffn_norm.to(device),
        router=w.router.to(device),
        experts=[ExpertWeights(e.gate.to(device), e.up.to(device), e.down.to(device))
                 for e in w.experts])
    return m


def forward_logits(model, token_ids, device="cpu", caches=None):
    cfg = model["cfg"]
    x = model["embd"].to(device)[torch.tensor(token_ids, device=device)]
    for ly, w0 in enumerate(model["layers"]):
        w = _on_device(w0, device)
        kw = {}
        if caches is not None:
            kw["kv_cache"] = caches[ly]
        x = transformer_block_forward(x, w, cfg, **kw)
    x = rms_norm(x, model["norm"].to(device), cfg.eps)
    return x @ model["head"].to(device).T


def greedy_generate(model, prompt, n_new, device="cpu"):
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


def test_moe_synthetic_gguf_roundtrip_both_archs():
    with tempfile.TemporaryDirectory() as td:
        for arch, seed in (("gemma4", 101), ("qwen4moe", 202)):
            path = Path(td) / f"{arch}.gguf"
            written = build_moe_gguf(path, arch, seed)
            model = load_moe_model(path, arch)
            assert set(model["reader"].tensor_names()) == set(written)
            gate_bytes = model["reader"].tensor_bytes("blk.0.ffn_gate_exps.weight")
            assert gate_bytes == written["blk.0.ffn_gate_exps.weight"].reshape(-1).tobytes()
            model["reader"].close()


def test_moe_prefill_decode_equivalence():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "qwen4moe.gguf"
        build_moe_gguf(path, "qwen4moe", 303)
        model = load_moe_model(path, "qwen4moe")
        prompt = [1, 5, 9]
        cached = greedy_generate(model, prompt, 6)
        ids = list(prompt)
        full = []
        for _ in range(6):
            logits = forward_logits(model, ids)
            nxt = int(torch.argmax(logits[-1]).item())
            full.append(nxt)
            ids.append(nxt)
        assert cached == full, (cached, full)
        assert len(cached) == 6 and all(0 <= t < VOCAB for t in cached)
        model["reader"].close()


def test_routing_actually_selects_experts():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "gemma4.gguf"
        build_moe_gguf(path, "gemma4", 404)
        model = load_moe_model(path, "gemma4")
        logits_a = forward_logits(model, [3, 1, 4])
        # permute expert weights: routing output must change
        experts = model["layers"][0].experts
        experts[0], experts[1] = experts[1], experts[0]
        logits_b = forward_logits(model, [3, 1, 4])
        assert not torch.allclose(logits_a, logits_b)
        experts[0], experts[1] = experts[1], experts[0]  # restore
        assert torch.allclose(forward_logits(model, [3, 1, 4]), logits_a)
        model["reader"].close()


def test_cpu_cuda_parity():
    assert torch.cuda.is_available()
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "gemma4.gguf"
        build_moe_gguf(path, "gemma4", 505)
        model = load_moe_model(path, "gemma4")
        prompt = [2, 7]
        cpu_gen = greedy_generate(model, prompt, 5, device="cpu")
        gpu_gen = greedy_generate(model, prompt, 5, device="cuda:0")
        assert cpu_gen == gpu_gen, (cpu_gen, gpu_gen)
        model["reader"].close()


def test_determinism():
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "qwen4moe.gguf"
        build_moe_gguf(path, "qwen4moe", 606)
        m1 = load_moe_model(path, "qwen4moe")
        g1 = greedy_generate(m1, [4, 2], 5)
        m1["reader"].close()
        m2 = load_moe_model(path, "qwen4moe")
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
    print(f"WHISP-SILICON-109 PASS: MoE synthetic-GGUF E2E ({len(tests)} tests) - "
          "gemma4 + qwen4moe")
    print("SILICON109_MOE_E2E_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
