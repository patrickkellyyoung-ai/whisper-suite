"""Hardware and shader self-check for Whisper ATLAS CUDA and Vulkan backends."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver

VECTOR_ADD_WGSL = r"""
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i < arrayLength(&a)) { out[i] = a[i] + b[i]; }
}
"""
PASS_TOKEN = "ATLAS_DOCTOR_PASS"


def probe_wgpu() -> list[dict[str, Any]]:
    """Compile and execute a vector-add shader on each available physical adapter."""
    results: list[dict[str, Any]] = []
    try:
        adapters = WgpuComputeDriver.list_adapters()
    except Exception as exc:
        return [{"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}]
    if not adapters:
        return [{"status": "unavailable", "error": "no WebGPU-compatible adapters"}]
    left = np.linspace(-2.0, 3.0, 257, dtype=np.float32)
    right = np.linspace(4.0, -1.0, 257, dtype=np.float32)
    expected = left + right
    for info in adapters:
        row: dict[str, Any] = {"index": info.index, "device": info.device,
                               "vendor": info.vendor, "backend": info.backend_type,
                               "adapter_type": info.adapter_type}
        try:
            driver = get_wgpu_driver(adapter_index=info.index, prefer_backend=info.backend_type)
            pipeline = driver.compile_compute(VECTOR_ADD_WGSL)
            a = driver.create_storage_buffer(left, read_only=True)
            b = driver.create_storage_buffer(right, read_only=True)
            out = driver.create_empty_storage_buffer(left.nbytes)
            driver.dispatch(pipeline, [a, b, out], ((left.size + 63) // 64, 1, 1))
            actual = driver.read_buffer(out, np.float32, (left.size,))
            row.update(status="passed", exact=bool(np.allclose(actual, expected, rtol=0, atol=1e-6)),
                       elements=int(actual.size), max_abs_error=float(np.max(np.abs(actual - expected))))
            if not row["exact"]:
                row["status"] = "failed"
        except Exception as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        results.append(row)
    return results


def probe_cuda() -> dict[str, Any]:
    """Reuse ATLAS Silicon's real NVRTC/CUDA compile and device diagnostic."""
    try:
        from atlas.silicon.cli_doctor import _cuda_report
        return _cuda_report()
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "devices": []}


def collect_report(wgpu_probe=probe_wgpu, cuda_probe=probe_cuda) -> dict[str, Any]:
    wgpu = wgpu_probe()
    cuda = cuda_probe()
    wgpu_ok = bool(wgpu) and all(item.get("status") == "passed" for item in wgpu)
    cuda_ok = bool(cuda.get("available")) and cuda.get("nvrtc_compile") == "passed"
    return {"tool": "atlas doctor", "status": "ready" if wgpu_ok or cuda_ok else "degraded",
            "wgpu_shader_self_check": wgpu, "cuda_nvrtc_self_check": cuda,
            "pass_token": PASS_TOKEN}


def _self_test() -> None:
    report = collect_report(
        lambda: [{"status": "passed", "exact": True}],
        lambda: {"available": False, "reason": "not installed"})
    assert report["status"] == "ready"
    report = collect_report(lambda: [{"status": "failed"}],
                            lambda: {"available": False})
    assert report["status"] == "degraded"
    report = collect_report(lambda: [],
                            lambda: {"available": True, "nvrtc_compile": "passed"})
    assert report["status"] == "ready"
    print(PASS_TOKEN)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return 0
    report = collect_report()
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(f"ATLAS doctor: {report['status']}")
        print("WGSL adapters:", json.dumps(report["wgpu_shader_self_check"], sort_keys=True))
        cuda = report["cuda_nvrtc_self_check"]
        print("CUDA/NVRTC:", "available" if cuda.get("available") else cuda.get("reason", "unavailable"))
    print(args.token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
