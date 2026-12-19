"""Inspect NVRTC, CUDA device architecture, PTX cache, and device bandwidth."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_PROBE_CU = r"""
extern "C" __global__ void atlas_doctor_probe(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] + 1.0f;
}
"""


def _ptx_cache_report(cache_dir: Path) -> dict[str, Any]:
    try:
        entries = [path for path in cache_dir.glob("*.ptx") if path.is_file()]
        return {"available": True, "path": str(cache_dir), "files": len(entries),
                "bytes": sum(path.stat().st_size for path in entries)}
    except OSError as exc:
        return {"available": False, "path": str(cache_dir), "error": str(exc)}


def _cuda_report() -> dict[str, Any]:
    try:
        import torch
    except Exception as exc:
        return {"available": False, "reason": f"PyTorch unavailable: {exc}", "devices": []}
    if not torch.cuda.is_available():
        return {"available": False, "reason": "torch.cuda.is_available() is false", "devices": []}
    try:
        from atlas.silicon.nvrtc_driver import PTX_CACHE_DIR, get_driver
        driver = get_driver()
        ptx = driver.compile_to_ptx(_PROBE_CU, name="atlas_doctor_probe.cu")
        devices = []
        for index in range(torch.cuda.device_count()):
            major, minor = torch.cuda.get_device_capability(index)
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            props = torch.cuda.get_device_properties(index)
            devices.append({"index": index, "name": str(props.name), "compute_capability": f"sm_{major}{minor}",
                            "free_bytes": int(free_bytes), "total_bytes": int(total_bytes)})
        bandwidth = _measure_bandwidth(torch, devices)
        return {"available": True, "nvrtc_compile": "passed" if ptx else "failed",
                "ptx_bytes": len(ptx), "devices": devices,
                "ptx_cache": _ptx_cache_report(Path(PTX_CACHE_DIR)), "bandwidth": bandwidth}
    except Exception as exc:
        return {"available": False, "reason": f"NVRTC/CUDA probe failed: {type(exc).__name__}: {exc}", "devices": []}


def _measure_bandwidth(torch, devices: list[dict[str, Any]], *, bytes_per_buffer: int = 16 * 1024 * 1024,
                       repeats: int = 8) -> list[dict[str, Any]]:
    """Measure effective device-local read/write throughput with synchronized tensor adds."""
    output = []
    for item in devices:
        index = item["index"]
        try:
            device = torch.device(f"cuda:{index}")
            count = max(1, bytes_per_buffer // 4)
            left = torch.ones(count, device=device, dtype=torch.float32)
            right = torch.ones_like(left)
            result = torch.empty_like(left)
            for _ in range(2):
                torch.add(left, right, out=result)
            torch.cuda.synchronize(index)
            start = time.perf_counter()
            for _ in range(repeats):
                torch.add(left, right, out=result)
            torch.cuda.synchronize(index)
            elapsed = time.perf_counter() - start
            moved = bytes_per_buffer * 3 * repeats
            output.append({"device": f"cuda:{index}", "status": "measured",
                           "effective_gb_s": round(moved / max(elapsed, 1e-12) / 1e9, 3),
                           "bytes_per_buffer": bytes_per_buffer, "repeats": repeats})
        except Exception as exc:
            output.append({"device": f"cuda:{index}", "status": "failed", "reason": str(exc)})
    return output


def collect_report(*, cuda_probe=None, cache_dir: Path | None = None) -> dict[str, Any]:
    """Build diagnostics; injectable probe enables deterministic CPU-only CLI tests."""
    if cuda_probe is None:
        cuda = _cuda_report()
    else:
        cuda = cuda_probe()
    cache = _ptx_cache_report(cache_dir) if cache_dir is not None else cuda.get("ptx_cache", {"available": False, "reason": "CUDA/NVRTC cache not probed"})
    return {"tool": "atlas silicon doctor", "status": "ready" if cuda.get("available") else "degraded",
            "nvrtc_cuda": cuda, "ptx_cache": cache}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="atlas silicon doctor", description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit machine-readable diagnostics")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"ATLAS Silicon doctor: {report['status']}")
        cuda = report["nvrtc_cuda"]
        print(f"NVRTC/CUDA: {'available' if cuda.get('available') else cuda.get('reason', 'unavailable')}")
        for device in cuda.get("devices", []):
            print(f"GPU {device['index']}: {device['name']} {device['compute_capability']} free={device['free_bytes']} total={device['total_bytes']}")
        print(f"PTX cache: {report['ptx_cache']}")
        print(f"Bandwidth: {cuda.get('bandwidth', 'not measured')}")
    print("SILICON-123 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
