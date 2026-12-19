"""Fresh-process cold/warm PTX startup with live NVRTC kernel verification.

Only nonce-named cache entries created by this benchmark are removed. No
shared-cache clearing, module-cache substitution, or cold OS page-cache claim.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KERNEL = r'''
extern "C" __global__ void affine(const float* x, float* out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = x[i] * 2.0f + 3.0f;
}
'''


def cache_path(source: str, arch: str) -> Path:
    from atlas.silicon.nvrtc_driver import PTX_CACHE_DIR
    # The bridge's flat cache key is arch + newline + complete source.
    key = hashlib.sha256(f"{arch}\n{source}".encode("utf-8")).hexdigest()[:24]
    return Path(PTX_CACHE_DIR) / f"{key}.ptx"


def worker(source_file: Path, device: int, expected_cache: str) -> dict:
    import torch
    from atlas.silicon.nvrtc_driver import get_driver

    source = source_file.read_text(encoding="utf-8")
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"compute_{major}{minor}"
    path = cache_path(source, arch)
    present = path.is_file()
    if present != (expected_cache == "hit"):
        raise RuntimeError(f"expected cache {expected_cache}, found present={present}: {path}")
    start = time.perf_counter_ns()
    driver = get_driver()
    with torch.cuda.device(device):
        torch.cuda.synchronize(device)
        setup_done = time.perf_counter_ns()
        ptx = driver.compile_to_ptx(source, arch=arch)
        compiled = time.perf_counter_ns()
        if path.read_bytes() != ptx:
            raise RuntimeError("PTX cache bytes differ from compiler result")
        count = 513
        x = torch.arange(count, dtype=torch.float32, device=f"cuda:{device}")
        out = torch.empty_like(x)
        function = driver.get_function(source, "affine", device_idx=device)
        loaded = time.perf_counter_ns()
        stream = torch.cuda.current_stream(device)
        driver.launch(function, (3, 1, 1), (256, 1, 1), [x, out, count],
                      stream_ptr=stream.cuda_stream)
        stream.synchronize()
        finished = time.perf_counter_ns()
        expected = torch.tensor([i * 2 + 3 for i in range(count)], dtype=torch.float32)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    return {
        "pid": os.getpid(), "device": device, "arch": arch,
        "cache_present_before": present,
        "ptx_sha256": hashlib.sha256(ptx).hexdigest(), "ptx_bytes": len(ptx),
        "bridge_setup_ms": (setup_done - start) / 1e6,
        "compile_or_disk_read_ms": (compiled - setup_done) / 1e6,
        "module_and_buffers_ms": (loaded - compiled) / 1e6,
        "first_launch_ms": (finished - loaded) / 1e6,
        "startup_ms": (finished - start) / 1e6,
        "verified_elements": count,
    }


def launch_worker(source: Path, device: int, expected_cache: str) -> dict:
    start = time.perf_counter_ns()
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", "--source", str(source),
         "--device", str(device), "--expected-cache", expected_cache],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    elapsed = time.perf_counter_ns() - start
    if result.returncode:
        raise RuntimeError(f"PTX benchmark worker failed: {result.stdout}\n{result.stderr}")
    report = json.loads(result.stdout)
    report["process_wall_ms"] = elapsed / 1e6
    return report


def run_benchmark(*, device: int = 0, repeats: int = 3) -> dict:
    import torch

    if type(device) is not int or not 0 <= device < torch.cuda.device_count():
        raise ValueError("CUDA device index is unavailable")
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("repeats must be an integer in 1..20")
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"compute_{major}{minor}"
    samples = []
    with tempfile.TemporaryDirectory(prefix="atlas_ptx_bench_") as folder:
        for _ in range(repeats):
            source = KERNEL + f"\n// private benchmark key {uuid.uuid4().hex}\n"
            source_file = Path(folder) / "affine.cu"
            source_file.write_text(source, encoding="utf-8")
            path = cache_path(source, arch)
            if path.exists():
                raise RuntimeError(f"private cold-cache key already exists: {path}")
            try:
                cold = launch_worker(source_file, device, "miss")
                warm = launch_worker(source_file, device, "hit")
                if cold["ptx_sha256"] != warm["ptx_sha256"]:
                    raise RuntimeError("fresh-process warm PTX differs from cold PTX")
                samples.append({"cold": cold, "warm": warm, "cache_file": str(path)})
            finally:
                if path.is_file():
                    path.unlink()
    metrics = ("bridge_setup_ms", "compile_or_disk_read_ms", "module_and_buffers_ms",
               "first_launch_ms", "startup_ms", "process_wall_ms")
    medians = {
        mode: {metric: statistics.median(row[mode][metric] for row in samples) for metric in metrics}
        for mode in ("cold", "warm")
    }
    return {
        "schema": "atlas.ptx-startup/v1", "device": device, "arch": arch,
        "gpu": torch.cuda.get_device_name(device), "samples": samples, "median": medians,
        "startup_speedup": medians["cold"]["startup_ms"] / medians["warm"]["startup_ms"],
        "scope": "fresh-process NVRTC bridge construction, PTX compile/read, module load and first launch "
                 "after CUDA architecture discovery; process_wall includes Python imports/verification; "
                 "no cold OS cache guarantee",
        "private_cache_entries_removed": True,
    }


def main() -> int:
    if len(sys.argv) == 1:
        import pytest
        code = pytest.main([str(ROOT / "tests" / "silicon" / "test_silicon_140_ptx_cache_bench.py"), "-q"])
        if code == 0:
            print("SILICON-140 PASS")
        return int(code)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--expected-cache", choices=("miss", "hit"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.source is None or args.expected_cache is None:
            parser.error("worker requires source and expected-cache")
        print(json.dumps(worker(args.source, args.device, args.expected_cache)))
        return 0
    report = run_benchmark(device=args.device, repeats=args.repeats)
    text = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
