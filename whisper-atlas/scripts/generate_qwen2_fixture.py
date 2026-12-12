"""ATLAS-099: Qwen2 synthetic golden fixture generator for Whisper ATLAS.

Builds a tiny deterministic 2-layer Qwen2-style model (RMSNorm + RoPE + GQA +
SwiGLU, with **biases on the Q/K/V projections** and none on O) and exports it as:

  * ``single_safetensors/model.safetensors`` + ``config.json`` (HF Qwen2Config style)
  * ``model_f32.gguf`` (GGUF v3, ``qwen2.*`` metadata incl. rms eps and bos/eos ids)
  * ``expected_logits_f32.npy`` and ``reference_outputs.json`` (exact PyTorch reference)

Then it VERIFIES the result independently: the safetensors weights are reloaded
into a fresh model and must reproduce the stored logits bit-for-bit, the GGUF is
re-parsed and every tensor is compared to the safetensors copy, the QKV biases
are proven to be non-zero and to change the output, and the config/GGUF
architecture keys are cross-checked.

Usage:
    python scripts/generate_qwen2_fixture.py [--out DIR]
Prints ``ATLAS-099 PASS`` when generation and verification both succeed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

MDS_DIR = Path(r"C:\Users\Kelly\Desktop\Projects\Model_Design_Studio")
if str(MDS_DIR) not in sys.path:
    sys.path.insert(0, str(MDS_DIR))
from mdesign_gguf_parser import _kv, _s, build_gguf, parse_gguf_file  # type: ignore  # noqa: E402

DEFAULT_OUT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\fixtures\golden_qwen2_tiny")

SEED = 20991
PROMPT_IDS = [1, 12, 34, 56, 78]

HF_CONFIG = {
    "architectures": ["Qwen2ForCausalLM"],
    "model_type": "qwen2",
    "vocab_size": 256,
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "intermediate_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "tie_word_embeddings": False,
}

BIAS_NAMES = ("q_proj", "k_proj", "v_proj")


class GoldenQwen2Tiny(nn.Module):
    """Reference 2-layer Qwen2 model: QKV biases, no O bias, SwiGLU, GQA, RoPE."""

    def __init__(self, cfg: dict = HF_CONFIG) -> None:
        super().__init__()
        self.vocab = cfg["vocab_size"]
        self.d_model = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = self.d_model // self.n_heads
        self.rope_theta = float(cfg["rope_theta"])
        self.eps = float(cfg["rms_norm_eps"])
        d_ff = cfg["intermediate_size"]
        self.embed_tokens = nn.Embedding(self.vocab, self.d_model)
        self.layers = nn.ModuleList()
        for _ in range(cfg["num_hidden_layers"]):
            self.layers.append(nn.ModuleDict({
                "q_proj": nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=True),
                "k_proj": nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=True),
                "v_proj": nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=True),
                "o_proj": nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False),
                "gate_proj": nn.Linear(self.d_model, d_ff, bias=False),
                "up_proj": nn.Linear(self.d_model, d_ff, bias=False),
                "down_proj": nn.Linear(d_ff, self.d_model, bias=False),
            }))
        n = cfg["num_hidden_layers"]
        self.in_norm = nn.ParameterList([nn.Parameter(torch.ones(self.d_model)) for _ in range(n)])
        self.post_norm = nn.ParameterList([nn.Parameter(torch.ones(self.d_model)) for _ in range(n)])
        self.norm = nn.Parameter(torch.ones(self.d_model))
        self.lm_head = nn.Linear(self.d_model, self.vocab, bias=False)

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * w

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        t, d = x.shape[2], x.shape[3]
        half = d // 2
        freqs = torch.exp(-math.log(self.rope_theta) * torch.arange(0, half, dtype=torch.float32) / half)
        ang = torch.outer(torch.arange(0, t, dtype=torch.float32), freqs)
        cos, sin = torch.cos(ang)[None, None], torch.sin(ang)[None, None]
        return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], dim=-1)

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        x = self.embed_tokens(idx)
        n_rep = self.n_heads // self.n_kv_heads
        for i, lyr in enumerate(self.layers):
            h = self._rms(x, self.in_norm[i])
            q = self._rope(lyr["q_proj"](h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2))
            k = self._rope(lyr["k_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2))
            v = lyr["v_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if n_rep > 1:
                k, v = k.repeat_interleave(n_rep, dim=1), v.repeat_interleave(n_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + lyr["o_proj"](attn.transpose(1, 2).contiguous().view(b, t, self.d_model))
            h2 = self._rms(x, self.post_norm[i])
            x = x + lyr["down_proj"](F.silu(lyr["gate_proj"](h2)) * lyr["up_proj"](h2))
        return self.lm_head(self._rms(x, self.norm))


def build_model() -> GoldenQwen2Tiny:
    """Deterministic model with clearly non-zero QKV biases."""
    torch.manual_seed(SEED)
    model = GoldenQwen2Tiny().eval()
    with torch.no_grad():
        for lyr in model.layers:
            for name in BIAS_NAMES:
                lyr[name].bias.copy_(torch.randn_like(lyr[name].bias) * 0.5)
    return model


def state_dict_of(model: GoldenQwen2Tiny) -> dict[str, torch.Tensor]:
    """HF-style Qwen2 tensor names (matches the llama fixture's naming scheme)."""
    f = lambda t: t.detach().cpu().float().contiguous()  # noqa: E731
    sd = {"model.embed_tokens.weight": f(model.embed_tokens.weight)}
    for i, lyr in enumerate(model.layers):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = f(model.in_norm[i])
        for name in ("q_proj", "k_proj", "v_proj"):
            sd[f"{p}.self_attn.{name}.weight"] = f(lyr[name].weight)
            sd[f"{p}.self_attn.{name}.bias"] = f(lyr[name].bias)
        sd[f"{p}.self_attn.o_proj.weight"] = f(lyr["o_proj"].weight)
        sd[f"{p}.post_attention_layernorm.weight"] = f(model.post_norm[i])
        for name in ("gate_proj", "up_proj", "down_proj"):
            sd[f"{p}.mlp.{name}.weight"] = f(lyr[name].weight)
    sd["model.norm.weight"] = f(model.norm)
    sd["lm_head.weight"] = f(model.lm_head.weight)
    return sd


def load_state_dict_into(model: GoldenQwen2Tiny, sd: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        model.embed_tokens.weight.copy_(sd["model.embed_tokens.weight"])
        for i, lyr in enumerate(model.layers):
            p = f"model.layers.{i}"
            model.in_norm[i].copy_(sd[f"{p}.input_layernorm.weight"])
            model.post_norm[i].copy_(sd[f"{p}.post_attention_layernorm.weight"])
            for name in ("q_proj", "k_proj", "v_proj"):
                lyr[name].weight.copy_(sd[f"{p}.self_attn.{name}.weight"])
                lyr[name].bias.copy_(sd[f"{p}.self_attn.{name}.bias"])
            lyr["o_proj"].weight.copy_(sd[f"{p}.self_attn.o_proj.weight"])
            for name in ("gate_proj", "up_proj", "down_proj"):
                lyr[name].weight.copy_(sd[f"{p}.mlp.{name}.weight"])
        model.norm.copy_(sd["model.norm.weight"])
        model.lm_head.weight.copy_(sd["lm_head.weight"])


def write_gguf(sd: dict[str, torch.Tensor], out_path: Path) -> None:
    c = HF_CONFIG
    kvs = [
        _kv("general.architecture", 8, _s("qwen2")),
        _kv("general.name", 8, _s("golden-qwen2-tiny")),
        _kv("general.alignment", 4, struct.pack("<I", 32)),
        _kv("qwen2.block_count", 4, struct.pack("<I", c["num_hidden_layers"])),
        _kv("qwen2.embedding_length", 4, struct.pack("<I", c["hidden_size"])),
        _kv("qwen2.attention.head_count", 4, struct.pack("<I", c["num_attention_heads"])),
        _kv("qwen2.attention.head_count_kv", 4, struct.pack("<I", c["num_key_value_heads"])),
        _kv("qwen2.feed_forward_length", 4, struct.pack("<I", c["intermediate_size"])),
        _kv("qwen2.context_length", 4, struct.pack("<I", c["max_position_embeddings"])),
        _kv("qwen2.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", c["rms_norm_eps"])),
        _kv("qwen2.rope.freq_base", 6, struct.pack("<f", c["rope_theta"])),
        _kv("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", c["bos_token_id"])),
        _kv("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", c["eos_token_id"])),
    ]
    entries, chunks, offset = [], [], 0
    for name, t in sd.items():
        raw = t.numpy().astype(np.float32).tobytes()
        pad = (32 - (len(raw) % 32)) % 32
        entries.append((name, tuple(int(d) for d in t.shape), 0, offset))  # type 0 = F32
        chunks.append(raw + b"\x00" * pad)
        offset += len(raw) + pad
    hdr = build_gguf(kvs, entries, version=3)
    out_path.write_bytes(hdr + b"\x00" * ((32 - (len(hdr) % 32)) % 32) + b"".join(chunks))


def generate(out_root: Path) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    model = build_model()
    sd = state_dict_of(model)

    single = out_root / "single_safetensors"
    single.mkdir(exist_ok=True)
    save_safetensors(sd, str(single / "model.safetensors"))
    (single / "config.json").write_text(json.dumps(HF_CONFIG, indent=2), encoding="utf-8")
    write_gguf(sd, out_root / "model_f32.gguf")

    logits = model(torch.tensor([PROMPT_IDS], dtype=torch.long)).numpy().astype(np.float32)
    np.save(out_root / "expected_logits_f32.npy", logits)

    seq, generated = list(PROMPT_IDS), []
    for _ in range(8):
        nxt = int(torch.argmax(model(torch.tensor([seq], dtype=torch.long))[0, -1]).item())
        generated.append(nxt)
        seq.append(nxt)

    ref = {
        "seed": SEED,
        "prompt_ids": PROMPT_IDS,
        "expected_greedy_next_8": generated,
        "logits_shape": list(logits.shape),
        "last_token_top5_ids": [int(i) for i in np.argsort(logits[0, -1])[-5:][::-1]],
        "tensor_count": len(sd),
        "bias_tensor_count": sum(1 for k in sd if k.endswith(".bias")),
        "model_f32_gguf_sha256": hashlib.sha256((out_root / "model_f32.gguf").read_bytes()).hexdigest(),
        "single_safetensors_sha256": hashlib.sha256((single / "model.safetensors").read_bytes()).hexdigest(),
    }
    (out_root / "reference_outputs.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    return ref


def verify(out_root: Path) -> list[str]:
    """Independently re-check a generated fixture; returns a list of problems (empty = verified)."""
    problems: list[str] = []
    ref = json.loads((out_root / "reference_outputs.json").read_text(encoding="utf-8"))
    cfg = json.loads((out_root / "single_safetensors" / "config.json").read_text(encoding="utf-8"))
    sd = load_safetensors(str(out_root / "single_safetensors" / "model.safetensors"))

    if cfg.get("model_type") != "qwen2" or cfg.get("architectures") != ["Qwen2ForCausalLM"]:
        problems.append("config.json is not a Qwen2 config")

    # 1. QKV biases exist for every layer, O has none, and they are genuinely non-zero.
    for i in range(cfg["num_hidden_layers"]):
        for name in BIAS_NAMES:
            b = sd.get(f"model.layers.{i}.self_attn.{name}.bias")
            if b is None:
                problems.append(f"missing bias layers.{i}.{name}")
            elif float(b.abs().max()) < 1e-3:
                problems.append(f"bias layers.{i}.{name} is ~zero")
        if f"model.layers.{i}.self_attn.o_proj.bias" in sd:
            problems.append(f"o_proj must not have a bias (layer {i})")

    if problems:  # structurally wrong: the numerical checks below would only raise KeyErrors
        return problems

    # 2. Fresh model + stored weights reproduces stored logits exactly.
    fresh = GoldenQwen2Tiny(cfg).eval()
    load_state_dict_into(fresh, sd)
    got = fresh(torch.tensor([ref["prompt_ids"]], dtype=torch.long)).numpy().astype(np.float32)
    want = np.load(out_root / "expected_logits_f32.npy")
    if got.shape != want.shape or not np.array_equal(got, want):
        problems.append(f"reloaded logits differ from stored (max abs {float(np.abs(got - want).max()):.3g})")
    if int(np.argmax(want[0, -1])) != ref["last_token_top5_ids"][0]:
        problems.append("top-1 id in reference_outputs.json disagrees with stored logits")

    # 3. The biases actually matter: zeroing them must change the logits.
    nobias = GoldenQwen2Tiny(cfg).eval()
    load_state_dict_into(nobias, sd)
    with torch.no_grad():
        for lyr in nobias.layers:
            for name in BIAS_NAMES:
                lyr[name].bias.zero_()
    delta = float(np.abs(nobias(torch.tensor([ref["prompt_ids"]], dtype=torch.long)).numpy() - want).max())
    if delta < 1e-3:
        problems.append(f"zeroing QKV biases barely changes logits ({delta:.3g}); bias path untested")

    # 4. GGUF round-trips: same tensors, same bytes, qwen2 keys present.
    parsed = parse_gguf_file(str(out_root / "model_f32.gguf"))
    if parsed.summary()["tensor_count"] != len(sd):
        problems.append("GGUF tensor count != safetensors tensor count")
    raw = (out_root / "model_f32.gguf").read_bytes()
    if {t.name for t in parsed.tensors} != set(sd):
        problems.append("GGUF tensor names differ from safetensors tensor names")
    for ti in parsed.tensors:
        n = int(np.prod(ti.dims)) * 4
        start = parsed.data_start + ti.offset
        chunk = np.frombuffer(raw[start:start + n], dtype=np.float32)
        if ti.name not in sd or chunk.size * 4 != n or not np.array_equal(chunk, sd[ti.name].numpy().reshape(-1)):
            problems.append(f"GGUF tensor {ti.name} differs from safetensors")
    if parsed.metadata.get("general.architecture") != "qwen2":
        problems.append("GGUF general.architecture is not qwen2")
    if parsed.metadata.get("qwen2.block_count") != cfg["num_hidden_layers"]:
        problems.append("GGUF qwen2.block_count disagrees with config.json")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    ref = generate(args.out)
    problems = verify(args.out)
    print(json.dumps({"out_root": str(args.out), **ref}, indent=2))
    if problems:
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        print("ATLAS-099 FAIL")
        return 1
    print("ATLAS-099 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
