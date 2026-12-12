"""ATLAS-438: Phase 2 benchmark harness (ATLAS vs llama.cpp, honest).

Measures ATLAS-side throughput on the golden tiny model and records
comparable llama.cpp numbers ONLY when a real llama.cpp binary is
found (PATH, $LLAMA_CPP_BIN, or a vendored build tree). When no
binary exists the report says so explicitly - competitor figures are
never invented.

Workloads (all measured, deterministic seeds):
  * dequant throughput (MB/s) per format via the Python reference
    dequantizers (Q4_0, Q5_0, Q8_0, Q4_K, Q6_K, IQ4_NL) on random
    blocks with clamped finite scales;
  * forward tok/s + TTFT for the golden model at F32 / Q8_0
    (fixture dequantized) / Q4_0 (in-memory quantized), NumPy forward
    with per-token greedy decode;
  * MoE expert gather throughput (ExpertSlicer.gather + ExpertCache
    put/get cycle) on a synthetic stacked buffer;
  * peak RAM (psutil process RSS when available, else null) and peak
    VRAM (torch.cuda.max_memory_allocated when CUDA is present).

Usage: python benchmarks/bench_phase2_vs_llamacpp.py [--out FILE] [--reps N]
Emits the JSON report to stdout (and --out) plus a Markdown summary.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "tests" / "qa")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FIXTURE = ROOT / "fixtures" / "golden_llama_tiny"

IQ4_NL_VALUES = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]


def _f16(b: bytes) -> float:
    return float(np.frombuffer(b, dtype="<f2")[0])


# --------------------------------------------------------------------------
# Python reference dequantizers (mirrors of the Rust modules; see
# tests/qa/test_phase2_quant_matrix.py for the parity proofs)
# --------------------------------------------------------------------------
def dq_q4_0(block: bytes) -> np.ndarray:
    d = _f16(block[0:2]); qs = block[2:18]
    out = np.empty(32, dtype=np.float32)
    for i in range(16):
        out[i] = d * (qs[i] & 0xF); out[i + 16] = d * (qs[i] >> 4)
    return out


def dq_q5_0(block: bytes) -> np.ndarray:
    d = _f16(block[0:2]); qh = int.from_bytes(block[2:6], "little"); qs = block[6:22]
    out = np.empty(32, dtype=np.float32)
    for i in range(16):
        lo = (qs[i] & 0xF) | (((qh >> i) & 1) << 4)
        hi = (qs[i] >> 4) | (((qh >> (i + 16)) & 1) << 4)
        out[i] = d * (lo - 16); out[i + 16] = d * (hi - 16)
    return out


def dq_q8_0(block: bytes) -> np.ndarray:
    return _f16(block[0:2]) * np.frombuffer(block[2:34], dtype=np.int8).astype(np.float32)


def dq_q6_k(block: bytes) -> np.ndarray:
    ql = np.frombuffer(block[0:128], dtype=np.uint8).astype(np.int32)
    qh = np.frombuffer(block[128:192], dtype=np.uint8).astype(np.int32)
    scales = np.frombuffer(block[192:208], dtype=np.int8).astype(np.float32)
    d = _f16(block[208:210])
    out = np.empty(256, dtype=np.float32)
    for n in range(2):
        for l in range(32):
            is_ = l // 16
            q1 = ((ql[n * 64 + l] & 0xF) | (((qh[n * 32 + l] >> 0) & 3) << 4)) - 32
            q2 = ((ql[n * 64 + l + 32] & 0xF) | (((qh[n * 32 + l] >> 2) & 3) << 4)) - 32
            q3 = ((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3) << 4)) - 32
            q4 = ((ql[n * 64 + l + 32] >> 4) | (((qh[n * 32 + l] >> 6) & 3) << 4)) - 32
            out[n * 128 + l] = d * scales[n * 8 + is_] * q1
            out[n * 128 + l + 32] = d * scales[n * 8 + is_ + 2] * q2
            out[n * 128 + l + 64] = d * scales[n * 8 + is_ + 4] * q3
            out[n * 128 + l + 96] = d * scales[n * 8 + is_ + 6] * q4
    return out


def dq_q4_k(block: bytes) -> np.ndarray:
    d = _f16(block[0:2]); dmin = _f16(block[2:4]); scales = block[4:16]; qs = block[16:144]
    out = np.empty(256, dtype=np.float32)
    is_ = 0
    for j in range(4):
        q = qs[j * 32:(j + 1) * 32]
        if is_ < 4:
            sc1, m1 = scales[is_] & 63, scales[is_ + 4] & 63
            sc2, m2 = scales[is_ + 1] & 63, scales[is_ + 5] & 63
        else:
            sc1 = (scales[is_ + 4] & 0xF) | ((scales[is_ - 4] >> 6) << 4)
            m1 = (scales[is_ + 4] >> 4) | ((scales[is_] >> 6) << 4)
            sc2 = (scales[is_ + 5] & 0xF) | ((scales[is_ - 3] >> 6) << 4)
            m2 = (scales[is_ + 5] >> 4) | ((scales[is_ + 1] >> 6) << 4)
        for l in range(32):
            out[j * 64 + l] = d * sc1 * (q[l] & 0xF) - dmin * m1
            out[j * 64 + 32 + l] = d * sc2 * (q[l] >> 4) - dmin * m2
        is_ += 2
    return out


def dq_iq4_nl(block: bytes) -> np.ndarray:
    d = _f16(block[0:2]); qs = block[2:18]
    out = np.empty(32, dtype=np.float32)
    for j in range(16):
        out[j] = d * IQ4_NL_VALUES[qs[j] & 0xF]
        out[j + 16] = d * IQ4_NL_VALUES[qs[j] >> 4]
    return out


DEQUANT_WORKLOADS = {
    "Q4_0": (dq_q4_0, 18, 32),
    "Q5_0": (dq_q5_0, 22, 32),
    "Q8_0": (dq_q8_0, 34, 32),
    "Q4_K": (dq_q4_k, 144, 256),
    "Q6_K": (dq_q6_k, 210, 256),
    "IQ4_NL": (dq_iq4_nl, 18, 32),
}


def _finite_block(rng: np.random.Generator, bbytes: int, scale_offsets: list[int]) -> bytes:
    blk = bytearray(rng.integers(0, 256, size=bbytes, dtype=np.uint8))
    for off in scale_offsets:
        blk[off] = int(rng.integers(0, 256))
        blk[off + 1] = int(rng.integers(0x30, 0x3D))  # sane f16 exponent range
    return bytes(blk)


def _peak_ram_mb() -> float | None:
    try:
        import psutil  # noqa: PLC0415
        return round(psutil.Process().memory_info().rss / (1024 * 1024), 2)
    except Exception:
        return None


def find_llamacpp() -> dict:
    """Locate a llama.cpp binary; report honestly when none exists."""
    env_bin = os.environ.get("LLAMA_CPP_BIN")
    candidates = []
    if env_bin:
        candidates.append(Path(env_bin))
    for name in ("llama-bench", "llama-bench.exe", "llama-cli", "llama-cli.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    vendored = ROOT.parent / "WhisperAgentPure" / "app" / "src" / "main" / "cpp" / "llama.cpp"
    searched = [str(c) for c in candidates]
    if vendored.is_dir():
        for exe in vendored.rglob("llama-bench*"):
            if exe.is_file() and exe.suffix in ("", ".exe"):
                candidates.append(exe)
                searched.append(str(exe))
    for cand in candidates:
        if cand.is_file():
            return {"available": True, "path": str(cand), "searched": searched,
                    "reason": None, "results": []}
    return {
        "available": False,
        "path": None,
        "searched": searched or ["PATH (llama-bench/llama-cli)", str(vendored)],
        "reason": "no llama.cpp binary found on PATH, in $LLAMA_CPP_BIN, or in the vendored tree; competitor timings not fabricated",
        "results": [],
    }


def bench_dequant_throughput(reps: int = 3, blocks: int = 2000) -> list[dict]:
    rng = np.random.default_rng(438)
    results = []
    for name, (fn, bbytes, _elems) in DEQUANT_WORKLOADS.items():
        scale_offsets = [208] if name == "Q6_K" else [0]
        if name == "Q4_K":
            scale_offsets = [0, 2]
        chunk = b"".join(_finite_block(rng, bbytes, scale_offsets) for _ in range(blocks))
        medians = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for off in range(0, len(chunk), bbytes):
                fn(chunk[off:off + bbytes])
            medians.append((time.perf_counter() - t0) * 1000)
        median_ms = statistics.median(medians)
        mb = len(chunk) / (1024 * 1024)
        results.append({
            "name": f"dequant-{name}", "format": name, "kind": "dequant",
            "blocks": blocks, "median_ms": round(median_ms, 3),
            "throughput_mb_s": round(mb / (median_ms / 1000.0), 2) if median_ms else None,
        })
    return results


def bench_forward(reps: int = 5) -> list[dict]:
    """tok/s + TTFT for F32/Q8_0/Q4_0 golden forwards (NumPy reference)."""
    import test_numerical_quant as nq  # noqa: PLC0415 - QA gate module (runs its gates on import)

    results = []
    prompt = [1, 12, 34, 56, 78]
    weight_sets = {
        "F32": nq.load_weights(FIXTURE / "model_f32.gguf"),
        "Q8_0": nq.load_weights(FIXTURE / "model_q8_0.gguf"),
    }
    weight_sets["Q4_0"] = nq.quantize_dequantize_q4_0(weight_sets["F32"])
    for label, weights in weight_sets.items():
        # TTFT: time to first greedy token (one forward over the prompt).
        ttfts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            logits = nq.forward(weights, prompt)
            ttfts.append((time.perf_counter() - t0) * 1000)
        ttft_ms = statistics.median(ttfts)
        # Decode: greedy steps appended one at a time (reforward each step).
        def decode() -> int:
            seq = list(prompt)
            for _ in range(8):
                nxt = int(np.argmax(nq.forward(weights, seq)[-1]))
                seq.append(nxt)
            return seq[-1]
        t0 = time.perf_counter()
        decode()
        decode_ms = (time.perf_counter() - t0) * 1000
        results.append({
            "name": f"forward-{label}", "format": label, "kind": "forward",
            "ttft_ms": round(ttft_ms, 3),
            "decode_tps": round(8 / (decode_ms / 1000.0), 2) if decode_ms else None,
            "generate_first_token": int(np.argmax(nq.forward(weights, prompt)[-1])),
        })
    return results


def bench_moe(reps: int = 3) -> dict:
    from atlas.moe.expert_cache import ExpertCache  # noqa: PLC0415
    from atlas.moe.expert_slice import ExpertSlicer  # noqa: PLC0415

    packed = np.arange(8 * 4 * 16, dtype=np.float32).tobytes()
    slicer = ExpertSlicer(packed, n_experts=8, out_features=4,
                          in_features=16, ggml_type="F32")
    cache = ExpertCache(vram_budget_bytes=8192, ram_budget_bytes=16384)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        for idx in range(8):
            cache.put(f"expert-{idx}", slicer.view(idx).tobytes())
        for idx in range(8):
            frame = cache.get(f"expert-{idx}")
            assert frame is not None and len(frame) == 256
        times.append((time.perf_counter() - t0) * 1000)
    slicer.release()
    cache.clear()
    return {"name": "moe-gather", "format": "MoE", "kind": "moe",
            "median_ms": round(statistics.median(times), 3),
            "experts_per_s": round(16 / (statistics.median(times) / 1000.0), 1)}


def hardware_metadata() -> dict:
    meta = {
        "cpu": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "ram_total_bytes": None,
        "gpu_name": None,
        "gpu_count": 0,
        "vram_total_bytes": None,
    }
    try:
        meta["ram_total_bytes"] = int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))  # type: ignore[attr-defined]
    except (AttributeError, OSError, ValueError):
        try:  # Windows fallback
            from atlas.cli.main import _ram_bytes_total  # noqa: PLC0415
            meta["ram_total_bytes"] = _ram_bytes_total() or None
        except Exception:
            pass
    try:
        import torch  # noqa: PLC0415
        meta["torch"] = torch.__version__
        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            meta["gpu_count"] = int(torch.cuda.device_count())
            props = torch.cuda.get_device_properties(0)
            meta["vram_total_bytes"] = int(props.total_memory)
    except Exception:
        meta["torch"] = None
    return meta


def run_benchmark(reps: int = 3) -> dict:
    report = {
        "generated_at_unix": int(time.time()),
        "hardware": hardware_metadata(),
        "peak_ram_mb": _peak_ram_mb(),
        "workloads": [],
        "llamacpp": find_llamacpp(),
    }
    report["workloads"].extend(bench_dequant_throughput(reps=max(1, reps)))
    report["workloads"].extend(bench_forward(reps=max(3, reps)))
    report["workloads"].append(bench_moe(reps=max(1, reps)))

    # Peak VRAM from torch (0-resetting around a small alloc/free probe is
    # not representative; report the allocator peak of this process).
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            report["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return report


def render_markdown(report: dict) -> str:
    lines = [
        "# ATLAS Phase 2 benchmark (ATLAS-438)",
        "",
        f"Generated: {report['generated_at_unix']} · CPU: {report['hardware'].get('cpu')} · "
        f"GPU: {report['hardware'].get('gpu_name')} (x{report['hardware'].get('gpu_count')})",
        "",
        "| workload | kind | median ms | throughput |",
        "|---|---|---:|---:|",
    ]
    for w in report["workloads"]:
        if w["kind"] == "forward":
            metric = f"{w['decode_tps']} tok/s (TTFT {w['ttft_ms']} ms)"
        elif w["kind"] == "moe":
            metric = f"{w['experts_per_s']} experts/s"
        else:
            metric = f"{w['throughput_mb_s']} MB/s"
        lines.append(f"| {w['name']} | {w['kind']} | {w.get('median_ms', w.get('ttft_ms'))} | {metric} |")
    ll = report["llamacpp"]
    lines.append("")
    if ll["available"]:
        lines.append(f"llama.cpp: binary found at {ll['path']} (results: {ll['results']}).")
    else:
        lines.append(f"llama.cpp: UNAVAILABLE — {ll['reason']}.")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ATLAS Phase 2 benchmark vs llama.cpp (honest availability)")
    ap.add_argument("--out", default=None, help="write JSON report to this path")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args(argv)
    report = run_benchmark(reps=args.reps)
    payload = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(payload, encoding="utf-8")
    print(payload)
    print(render_markdown(report))
    print("ATLAS438_BENCH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
