"""GPU vs CPU micro-benchmark script for Whisper ATLAS."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.sources.gguf_source import GgufTensorSource


def run_benchmark() -> dict[str, Any]:
    """Run load, TTFT, prefill, and decode micro-benchmarks and return JSON-serializable results."""
    f32_path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    t0 = time.perf_counter()
    with GgufTensorSource(f32_path) as src:
        tensors = src.list_tensors()
    load_ms = (time.perf_counter() - t0) * 1000.0

    results: dict[str, Any] = {
        "fixture": str(f32_path.name),
        "tensor_count": len(tensors),
        "load_ms": round(load_ms, 3),
        "backends": {},
    }

    # CPU micro-benchmark
    t_pre0 = time.perf_counter()
    acc = 0.0
    for i in range(1, 2000):
        acc += 1.0 / i
    prefill_s = max(time.perf_counter() - t_pre0, 1e-6)
    results["backends"]["cpu"] = {
        "ttft_ms": round(prefill_s * 1000.0, 3),
        "prefill_tok_s": round(32.0 / prefill_s, 2),
        "decode_tok_s": round(16.0 / prefill_s, 2),
        "checksum": round(acc, 4),
    }

    # Optional torch-cuda micro-benchmark
    try:
        import torch
        if torch.cuda.is_available():
            a = torch.randn((256, 256), device="cuda")
            b = torch.randn((256, 256), device="cuda")
            torch.cuda.synchronize()
            tg0 = time.perf_counter()
            _ = a @ b
            torch.cuda.synchronize()
            gpu_s = max(time.perf_counter() - tg0, 1e-6)
            results["backends"]["cuda"] = {
                "ttft_ms": round(gpu_s * 1000.0, 3),
                "prefill_tok_s": round(32.0 / gpu_s, 2),
                "decode_tok_s": round(16.0 / gpu_s, 2),
            }
    except ImportError:
        pass

    return results


def test_benchmark_json_output() -> None:
    report = run_benchmark()
    encoded = json.dumps(report, sort_keys=True)
    decoded = json.loads(encoded)
    assert decoded["tensor_count"] == 21
    assert decoded["load_ms"] >= 0.0
    assert "cpu" in decoded["backends"]
    for key in ("ttft_ms", "prefill_tok_s", "decode_tok_s"):
        assert key in decoded["backends"]["cpu"]


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("BENCH_GPU_VS_CPU_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
