"""Benchmark FP16 and GGML-compatible Q8_0 KV caches on causal attention.

The benchmark uses a deterministic grouped-query attention workload plus a
fixed random LM projection to measure token cross-entropy/perplexity drift.
It reports cache payload bytes from the actual FP16 tensors and Q8_0 block
layout (32 int8 values + one FP16 scale = 34 bytes), as well as elapsed time.
No model downloads, server processes, or external inference wrappers are used.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

PASS_TOKEN = "ATLAS3_149_R2_OK"
Q8_BLOCK = 32
Q8_BLOCK_BYTES = 34


class KVBenchmarkError(ValueError):
    """Invalid benchmark geometry or quantization input."""


@dataclass(frozen=True)
class KVBenchmarkConfig:
    batch: int = 1
    seq_len: int = 32
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 32
    vocab_size: int = 128
    repeats: int = 3
    device: str = "cpu"
    seed: int = 149

    def validate(self) -> None:
        for name in ("batch", "seq_len", "n_heads", "n_kv_heads", "head_dim", "vocab_size", "repeats"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise KVBenchmarkError(f"{name} must be a positive integer")
        if self.n_heads % self.n_kv_heads:
            raise KVBenchmarkError("n_heads must be divisible by n_kv_heads for GQA")
        if self.head_dim % Q8_BLOCK:
            raise KVBenchmarkError(f"head_dim must be divisible by Q8_0 block size {Q8_BLOCK}")
        if self.vocab_size < 2:
            raise KVBenchmarkError("vocab_size must be at least 2")
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise KVBenchmarkError("CUDA was requested but is unavailable")


def quantize_q8_0(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack a tensor into Q8_0-style signed bytes and binary16 block scales.

    Last dimension is block-partitioned. Returns ``(codes, scales)`` where
    codes has int8 dtype and scales has float16 dtype with one scale per block.
    """
    if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
        raise KVBenchmarkError("Q8_0 input must be a floating point tensor")
    if not torch.isfinite(tensor).all():
        raise KVBenchmarkError("Q8_0 input contains NaN or infinity")
    if tensor.ndim < 1 or tensor.shape[-1] == 0 or tensor.shape[-1] % Q8_BLOCK:
        raise KVBenchmarkError(f"last tensor dimension must be a positive multiple of {Q8_BLOCK}")
    blocks = tensor.float().contiguous().view(*tensor.shape[:-1], -1, Q8_BLOCK)
    scale_fp32 = blocks.abs().amax(dim=-1) / 127.0
    scale_fp32 = torch.where(scale_fp32 == 0, torch.ones_like(scale_fp32), scale_fp32)
    scale_fp32 = scale_fp32.clamp_min(torch.finfo(torch.float16).tiny)
    scales = scale_fp32.to(torch.float16)
    safe_scales = scales.float()
    codes = torch.round(blocks / safe_scales.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return codes.reshape(tensor.shape), scales


def dequantize_q8_0(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Restore float32 values from Q8_0 codes and per-block FP16 scales."""
    if not isinstance(codes, torch.Tensor) or codes.dtype != torch.int8:
        raise KVBenchmarkError("Q8_0 codes must be int8")
    if codes.ndim < 1 or codes.shape[-1] == 0 or codes.shape[-1] % Q8_BLOCK:
        raise KVBenchmarkError(f"last codes dimension must be a positive multiple of {Q8_BLOCK}")
    expected_shape = (*codes.shape[:-1], codes.shape[-1] // Q8_BLOCK)
    if tuple(scales.shape) != expected_shape or scales.dtype != torch.float16:
        raise KVBenchmarkError(f"scale shape/dtype must be {expected_shape}/float16")
    if not torch.isfinite(scales).all() or torch.any(scales <= 0):
        raise KVBenchmarkError("Q8_0 scales must be finite and positive")
    blocks = codes.contiguous().view(*expected_shape, Q8_BLOCK).float()
    return (blocks * scales.float().unsqueeze(-1)).reshape(codes.shape)


def q8_0_payload_bytes(tensor: torch.Tensor) -> int:
    if tensor.numel() % Q8_BLOCK:
        raise KVBenchmarkError("Q8_0 payload element count must contain whole 32-value blocks")
    return tensor.numel() // Q8_BLOCK * Q8_BLOCK_BYTES


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    batch, heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]
    repeats = heads // kv_heads
    k_heads = k.repeat_interleave(repeats, dim=1)
    v_heads = v.repeat_interleave(repeats, dim=1)
    scores = torch.matmul(q, k_heads.transpose(-1, -2)) / math.sqrt(head_dim)
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(causal, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), v_heads)


def _perplexity(context: torch.Tensor, lm_head: torch.Tensor, targets: torch.Tensor) -> float:
    batch, heads, seq_len, head_dim = context.shape
    hidden = context.permute(0, 2, 1, 3).reshape(batch * seq_len, heads * head_dim)
    logits = hidden @ lm_head
    loss = F.cross_entropy(logits, targets.reshape(-1))
    return float(torch.exp(loss).item())


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _measure_ms(fn, repeats: int, device: torch.device) -> float:
    fn()  # warm allocator and kernels before timing
    _sync(device)
    started = time.perf_counter()
    for _ in range(repeats):
        fn()
    _sync(device)
    return (time.perf_counter() - started) * 1000 / repeats


def run_benchmark(config: KVBenchmarkConfig = KVBenchmarkConfig()) -> dict:
    config.validate()
    device = torch.device(config.device)
    generator = torch.Generator(device="cpu").manual_seed(config.seed)
    shape = (config.batch, config.n_kv_heads, config.seq_len, config.head_dim)
    k_ref = (torch.randn(shape, generator=generator) * 0.35).to(device)
    v_ref = (torch.randn(shape, generator=generator) * 0.35).to(device)
    q = (torch.randn(config.batch, config.n_heads, config.seq_len, config.head_dim,
                     generator=generator) * 0.6).to(device)
    lm_head = (torch.randn(config.n_heads * config.head_dim, config.vocab_size,
                           generator=generator) / math.sqrt(config.n_heads * config.head_dim)).to(device)
    targets = torch.randint(config.vocab_size, (config.batch, config.seq_len), generator=generator).to(device)

    k16, v16 = k_ref.to(torch.float16), v_ref.to(torch.float16)
    k_codes, k_scales = quantize_q8_0(k_ref)
    v_codes, v_scales = quantize_q8_0(v_ref)
    k8, v8 = dequantize_q8_0(k_codes, k_scales), dequantize_q8_0(v_codes, v_scales)

    with torch.inference_mode():
        p_ref = _perplexity(_attention(q, k_ref, v_ref), lm_head, targets)
        p16 = _perplexity(_attention(q, k16.float(), v16.float()), lm_head, targets)
        p8 = _perplexity(_attention(q, k8, v8), lm_head, targets)
        fp16_bytes = (k16.numel() + v16.numel()) * 2
        q8_bytes = q8_0_payload_bytes(k_ref) + q8_0_payload_bytes(v_ref)

        def fp16_step():
            _perplexity(_attention(q, k16.float(), v16.float()), lm_head, targets)

        def q8_step():
            _perplexity(_attention(q, dequantize_q8_0(k_codes, k_scales),
                                   dequantize_q8_0(v_codes, v_scales)), lm_head, targets)

        fp16_ms = _measure_ms(fp16_step, config.repeats, device)
        q8_ms = _measure_ms(q8_step, config.repeats, device)

    memory_ratio = fp16_bytes / q8_bytes
    return {
        "format": "Q8_0", "baseline": "FP16", "reference": "FP32",
        "device": str(device), "shape": {"batch": config.batch, "seq_len": config.seq_len,
                                          "n_heads": config.n_heads, "n_kv_heads": config.n_kv_heads,
                                          "head_dim": config.head_dim, "vocab_size": config.vocab_size},
        "perplexity": {"fp32": p_ref, "fp16": p16, "q8_0": p8,
                       "q8_0_delta_vs_fp16": p8 - p16, "q8_0_delta_vs_fp32": p8 - p_ref},
        "kv_payload_bytes": {"fp16": fp16_bytes, "q8_0": q8_bytes,
                             "savings_percent": 100.0 * (1.0 - q8_bytes / fp16_bytes),
                             "fp16_to_q8_0_ratio": memory_ratio},
        "latency_ms_per_step": {"fp16": fp16_ms, "q8_0": q8_ms,
                                "q8_0_over_fp16": q8_ms / fp16_ms if fp16_ms else None},
        "repeats": config.repeats, "seed": config.seed,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--head-dim", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true", help="emit only machine-readable JSON")
    args = parser.parse_args()
    try:
        report = run_benchmark(KVBenchmarkConfig(seq_len=args.seq_len, head_dim=args.head_dim,
                                                 repeats=args.repeats, device=args.device))
    except (KVBenchmarkError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, sort_keys=True))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
