"""Day 0 Golden Reference Fixture Generator for Whisper ATLAS.

Creates a tiny deterministic 2-layer Llama-style model exported identically into:
  1. GGUF v3 F32 (`model_f32.gguf`)
  2. GGUF v3 Q8_0/I8 (`model_q8_0.gguf`)
  3. Single-file Safetensors (`single_safetensors/model.safetensors`)
  4. 2-Shard Safetensors (`sharded_safetensors/model-00001-of-00002.safetensors`, ...)
  5. Corrupt negative fixtures (`corrupt/truncated.gguf`, `corrupt/bad_magic.gguf`, `corrupt/bad_header.safetensors`)
  6. Exact PyTorch numerical reference outputs (`expected_logits_f32.npy`, `reference_outputs.json`)
"""
from __future__ import annotations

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
from safetensors.torch import save_file as save_safetensors

# Reuse existing battle-tested GGUF binary builder from Model_Design_Studio
MDS_DIR = Path(r"C:\Users\Kelly\Desktop\Projects\Model_Design_Studio")
if str(MDS_DIR) not in sys.path:
    sys.path.insert(0, str(MDS_DIR))
from mdesign_gguf_parser import build_gguf, parse_gguf_file, _kv, _s  # type: ignore

OUT_ROOT = Path(r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\fixtures\golden_llama_tiny")


class GoldenLlamaTiny(nn.Module):
    """Exact 2-layer Llama-style reference model (RMSNorm + RoPE + GQA + SwiGLU)."""

    def __init__(self, vocab: int = 256, d_model: int = 64, n_layers: int = 2, n_heads: int = 4, n_kv_heads: int = 2, d_ff: int = 128) -> None:
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff
        self.rope_theta = 10000.0
        self.eps = 1e-6

        self.embed_tokens = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList()
        for _ in range(n_layers):
            self.layers.append(nn.ModuleDict({
                "input_layernorm": nn.ParameterList([nn.Parameter(torch.ones(d_model))]),
                "q_proj": nn.Linear(d_model, n_heads * self.head_dim, bias=False),
                "k_proj": nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False),
                "v_proj": nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False),
                "o_proj": nn.Linear(n_heads * self.head_dim, d_model, bias=False),
                "post_attention_layernorm": nn.ParameterList([nn.Parameter(torch.ones(d_model))]),
                "gate_proj": nn.Linear(d_model, d_ff, bias=False),
                "up_proj": nn.Linear(d_model, d_ff, bias=False),
                "down_proj": nn.Linear(d_ff, d_model, bias=False),
            }))
        self.norm = nn.Parameter(torch.ones(d_model))
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def _rms(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * w

    def _rope(self, x: torch.Tensor) -> torch.Tensor:
        _, _, t, d = x.shape
        half = d // 2
        freqs = torch.exp(-math.log(self.rope_theta) * torch.arange(0, half, dtype=torch.float32) / half)
        pos = torch.arange(0, t, dtype=torch.float32)
        ang = torch.outer(pos, freqs)
        cos = torch.cos(ang)[None, None, :, :]
        sin = torch.sin(ang)[None, None, :, :]
        return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], dim=-1)

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        x = self.embed_tokens(idx)
        n_rep = self.n_heads // self.n_kv_heads
        for lyr in self.layers:
            h = self._rms(x, lyr["input_layernorm"][0])
            q = self._rope(lyr["q_proj"](h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2))
            k = self._rope(lyr["k_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2))
            v = lyr["v_proj"](h).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
            if n_rep > 1:
                k = k.repeat_interleave(n_rep, dim=1)
                v = v.repeat_interleave(n_rep, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + lyr["o_proj"](attn.transpose(1, 2).contiguous().view(b, t, self.d_model))
            h2 = self._rms(x, lyr["post_attention_layernorm"][0])
            x = x + lyr["down_proj"](F.silu(lyr["gate_proj"](h2)) * lyr["up_proj"](h2))
        return self.lm_head(self._rms(x, self.norm))


def _canonical_state_dict(model: GoldenLlamaTiny) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {"model.embed_tokens.weight": model.embed_tokens.weight.detach().cpu().float().contiguous()}
    for i, lyr in enumerate(model.layers):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = lyr["input_layernorm"][0].detach().cpu().float().contiguous()
        sd[f"{p}.self_attn.q_proj.weight"] = lyr["q_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.self_attn.k_proj.weight"] = lyr["k_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.self_attn.v_proj.weight"] = lyr["v_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.self_attn.o_proj.weight"] = lyr["o_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.post_attention_layernorm.weight"] = lyr["post_attention_layernorm"][0].detach().cpu().float().contiguous()
        sd[f"{p}.mlp.gate_proj.weight"] = lyr["gate_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.mlp.up_proj.weight"] = lyr["up_proj"].weight.detach().cpu().float().contiguous()
        sd[f"{p}.mlp.down_proj.weight"] = lyr["down_proj"].weight.detach().cpu().float().contiguous()
    sd["model.norm.weight"] = model.norm.detach().cpu().float().contiguous()
    sd["lm_head.weight"] = model.lm_head.weight.detach().cpu().float().contiguous()
    return sd


def _write_gguf(sd: dict[str, torch.Tensor], out_path: Path, quant_i8: bool = False) -> None:
    kvs = [
        _kv("general.architecture", 8, _s("llama")),
        _kv("general.name", 8, _s("golden-llama-tiny")),
        _kv("general.alignment", 4, struct.pack("<I", 32)),
        _kv("llama.block_count", 4, struct.pack("<I", 2)),
        _kv("llama.embedding_length", 4, struct.pack("<I", 64)),
        _kv("llama.attention.head_count", 4, struct.pack("<I", 4)),
        _kv("llama.attention.head_count_kv", 4, struct.pack("<I", 2)),
        _kv("llama.feed_forward_length", 4, struct.pack("<I", 128)),
        _kv("llama.context_length", 4, struct.pack("<I", 256)),
        _kv("llama.rope.freq_base", 6, struct.pack("<f", 10000.0)),
    ]
    entries = []
    chunks = []
    scales = {}
    offset = 0
    for name, t in sd.items():
        arr = t.numpy().astype(np.float32)
        if quant_i8 and arr.ndim >= 2:
            m = float(np.max(np.abs(arr)))
            s = m / 127.0 if m > 1e-12 else 1.0
            q = np.clip(np.round(arr / s), -127, 127).astype(np.int8)
            scales[name] = s
            raw = q.tobytes()
            ttype = 24  # GGML I8
        else:
            raw = arr.tobytes()
            ttype = 0  # GGML F32
        pad = (32 - (len(raw) % 32)) % 32
        entries.append((name, tuple(int(d) for d in arr.shape), ttype, offset))
        chunks.append(raw + b"\x00" * pad)
        offset += len(raw) + pad
    if scales:
        kvs.append(_kv("atlas.q8_scales_json", 8, _s(json.dumps(scales))))
    hdr = build_gguf(kvs, entries, version=3)
    hdr_pad = (32 - (len(hdr) % 32)) % 32
    out_path.write_bytes(hdr + b"\x00" * hdr_pad + b"".join(chunks))
    parsed = parse_gguf_file(str(out_path))
    assert parsed.version == 3 and parsed.summary()["tensor_count"] == len(sd)


def main() -> None:
    torch.manual_seed(1337)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    model = GoldenLlamaTiny().eval()
    sd = _canonical_state_dict(model)

    # 1. GGUF F32 & Q8/I8
    _write_gguf(sd, OUT_ROOT / "model_f32.gguf", quant_i8=False)
    _write_gguf(sd, OUT_ROOT / "model_q8_0.gguf", quant_i8=True)

    # 2. Config JSON (HF LlamaConfig compatible)
    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 256,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "intermediate_size": 128,
        "max_position_embeddings": 256,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }

    # 3. Single Safetensors directory
    single_dir = OUT_ROOT / "single_safetensors"
    single_dir.mkdir(exist_ok=True)
    save_safetensors(sd, str(single_dir / "model.safetensors"))
    (single_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    # 4. 2-Shard Safetensors directory
    shard_dir = OUT_ROOT / "sharded_safetensors"
    shard_dir.mkdir(exist_ok=True)
    keys = list(sd.keys())
    mid = len(keys) // 2
    s1 = {k: sd[k] for k in keys[:mid]}
    s2 = {k: sd[k] for k in keys[mid:]}
    save_safetensors(s1, str(shard_dir / "model-00001-of-00002.safetensors"))
    save_safetensors(s2, str(shard_dir / "model-00002-of-00002.safetensors"))
    wmap = {k: "model-00001-of-00002.safetensors" for k in s1}
    wmap.update({k: "model-00002-of-00002.safetensors" for k in s2})
    (shard_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": sum(t.numel() * 4 for t in sd.values())}, "weight_map": wmap}, indent=2),
        encoding="utf-8",
    )
    (shard_dir / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    # 5. Corrupt fixtures for adversarial QA
    corrupt_dir = OUT_ROOT / "corrupt"
    corrupt_dir.mkdir(exist_ok=True)
    (corrupt_dir / "bad_magic.gguf").write_bytes(b"NOPE" + b"\x00" * 64)
    (corrupt_dir / "truncated.gguf").write_bytes((OUT_ROOT / "model_f32.gguf").read_bytes()[:48])
    (corrupt_dir / "bad_header.safetensors").write_bytes(struct.pack("<Q", 999999999) + b"{broken")

    # 6. Golden numerical reference outputs
    prompt_ids = [1, 12, 34, 56, 78]
    logits = model(torch.tensor([prompt_ids], dtype=torch.long)).numpy().astype(np.float32)
    np.save(OUT_ROOT / "expected_logits_f32.npy", logits)

    # Greedy 8-token continuation
    seq = list(prompt_ids)
    generated = []
    for _ in range(8):
        out = model(torch.tensor([seq], dtype=torch.long))
        nxt = int(torch.argmax(out[0, -1]).item())
        generated.append(nxt)
        seq.append(nxt)

    ref = {
        "prompt_ids": prompt_ids,
        "expected_greedy_next_8": generated,
        "logits_shape": list(logits.shape),
        "last_token_top5_ids": [int(i) for i in np.argsort(logits[0, -1])[-5:][::-1]],
        "tensor_count": len(sd),
        "model_f32_gguf_sha256": hashlib.sha256((OUT_ROOT / "model_f32.gguf").read_bytes()).hexdigest(),
        "single_safetensors_sha256": hashlib.sha256((single_dir / "model.safetensors").read_bytes()).hexdigest(),
    }
    (OUT_ROOT / "reference_outputs.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    print(json.dumps({"ok": True, "out_root": str(OUT_ROOT), **ref}, indent=2))


if __name__ == "__main__":
    main()
