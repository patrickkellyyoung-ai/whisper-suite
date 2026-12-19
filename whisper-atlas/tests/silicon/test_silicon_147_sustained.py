"""SILICON-147: Multi-GPU thermal & sustained 60-second decode stability test.

Runs a deterministic NVRTC-compiled compute kernel (``atlas.silicon.
nvrtc_driver.get_driver()``, zero nvcc) in a round-robin loop across
every available CUDA device for a sustained window (default 60s,
``WHISPER_SUSTAINED_SECONDS`` to override), sampling ``nvidia-smi``
temperature/utilization/power along the way. Stability evidence:
zero launch errors, final checksum matches the NumPy float32 golden
for the same recurrence, and the last-5s launch rate stays within
50% of the first-5s rate (no thermal collapse). Long-running by
design — the short sanity test covers the same machinery in ~3s.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

SUSTAINED_KERNEL = r"""
extern "C" __global__ void sustained_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int n, int iters, int wn)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    for (int r = 0; r < iters; r++) {
        v = v * 1.000001f + w[idx % wn] * 0.000001f;
    }
    y[idx] = v;
}
"""

N = 262_144
WN = 1024
ITERS = 2000


def parse_nvidia_smi(text: str) -> list[dict]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    rows = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "temperature_c": float(parts[1]),
                "utilization_pct": float(parts[2]),
                "power_w": float(parts[3]),
            })
        except ValueError:
            continue
    return rows


def sample_temps() -> list[dict] | None:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=index,temperature.gpu,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return parse_nvidia_smi(proc.stdout)


def golden_sustained(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """NumPy float32 mirror of the kernel recurrence."""
    v = x.astype(np.float32).copy()
    wv = np.tile(w, int(np.ceil(v.size / w.size)))[: v.size].astype(np.float32)
    for _ in range(ITERS):
        v = (v * np.float32(1.000001) + wv * np.float32(0.000001)).astype(np.float32)
    return v


def run_sustained(duration_s: float, *, devices: list[int] | None = None) -> dict:
    from atlas.silicon.nvrtc_driver import get_driver

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    devices = devices if devices is not None else list(range(torch.cuda.device_count()))
    drv = get_driver()
    rng = np.random.default_rng(147)
    x_np = rng.standard_normal(N).astype(np.float32)
    w_np = rng.standard_normal(WN).astype(np.float32)
    golden = golden_sustained(x_np, w_np)

    per_device = {}
    for dev in devices:
        per_device[dev] = {
            "x": torch.from_numpy(x_np).to(f"cuda:{dev}"),
            "w": torch.from_numpy(w_np).to(f"cuda:{dev}"),
            "y": torch.empty(N, device=f"cuda:{dev}", dtype=torch.float32),
            "fn": drv.get_function(SUSTAINED_KERNEL, "sustained_kernel", device_idx=dev),
        }

    grid = ((N + 255) // 256, 1, 1)
    block = (256, 1, 1)
    stamps: list[tuple[float, int]] = []  # (elapsed_s, launch_count_total)
    temps: list[tuple[float, list[dict]]] = []
    errors: list[str] = []
    launches = 0
    start = time.perf_counter()
    next_sample = start
    turn = 0
    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= duration_s:
            break
        dev = devices[turn % len(devices)]
        turn += 1
        slot = per_device[dev]
        try:
            torch.cuda.set_device(dev)
            drv.launch(slot["fn"], grid, block,
                       [slot["x"], slot["w"], slot["y"],
                        __import__("ctypes").c_int(N),
                        __import__("ctypes").c_int(ITERS),
                        __import__("ctypes").c_int(WN)])
            launches += 1
        except Exception as exc:  # noqa: BLE001 - stability means counting, not crashing
            errors.append(f"cuda:{dev} launch {launches}: {type(exc).__name__}: {exc}")
            if len(errors) >= 5:
                break
        now = time.perf_counter()
        stamps.append((now - start, launches))
        if now >= next_sample:
            sampled = sample_temps()
            if sampled is not None:
                temps.append((now - start, sampled))
            next_sample = now + 2.0
    elapsed_total = time.perf_counter() - start

    # Final deterministic checksum on device 0 vs the golden recurrence.
    slot0 = per_device[devices[0]]
    torch.cuda.set_device(devices[0])
    drv.launch(slot0["fn"], grid, block,
               [slot0["x"], slot0["w"], slot0["y"],
                __import__("ctypes").c_int(N),
                __import__("ctypes").c_int(ITERS),
                __import__("ctypes").c_int(WN)])
    torch.cuda.synchronize(devices[0])
    got = slot0["y"].detach().cpu().numpy()
    checksum_diff = float(np.max(np.abs(got - golden)))

    def rate(window_start: float, window_end: float) -> float:
        def count_at(t: float) -> int:
            return max((c for ts, c in stamps if ts <= t), default=0)

        if window_end <= window_start:
            return 0.0
        return (count_at(window_end) - count_at(window_start)) / (window_end - window_start)

    first_rate = rate(0.0, min(5.0, duration_s))
    last_rate = rate(max(0.0, duration_s - 5.0), duration_s)
    return {
        "devices": devices,
        "duration_s": round(elapsed_total, 2),
        "launches": launches,
        "launches_per_sec": round(launches / elapsed_total, 2) if elapsed_total else 0.0,
        "first_window_rate": round(first_rate, 2),
        "last_window_rate": round(last_rate, 2),
        "rate_ratio_last_first": round(last_rate / first_rate, 3) if first_rate else 0.0,
        "errors": errors,
        "checksum_diff": checksum_diff,
        "temp_samples": [(round(t, 1), rows) for t, rows in temps],
        "max_temp_c": max(
            (row["temperature_c"] for _t, rows in temps for row in rows), default=None),
    }


def test_short_sustained_sanity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    report = run_sustained(3.0)
    assert report["launches"] > 0
    assert report["errors"] == []
    assert report["checksum_diff"] < 1e-3


def test_nvidia_smi_parser():
    text = "0, 55, 98, 41.20\n1, 61, 87, 38.50\n"
    rows = parse_nvidia_smi(text)
    assert rows == [
        {"index": 0, "temperature_c": 55.0, "utilization_pct": 98.0, "power_w": 41.2},
        {"index": 1, "temperature_c": 61.0, "utilization_pct": 87.0, "power_w": 38.5},
    ]
    assert parse_nvidia_smi("garbage\n") == []


def test_sustained_60s_multi_gpu_stability():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available on this host")
    duration = float(os.environ.get("WHISPER_SUSTAINED_SECONDS", "60"))
    report = run_sustained(duration)
    print(f"[SILICON-147] devices={report['devices']} duration={report['duration_s']}s "
          f"launches={report['launches']} rate={report['launches_per_sec']}/s "
          f"ratio={report['rate_ratio_last_first']} max_temp={report['max_temp_c']} "
          f"errors={len(report['errors'])} checksum_diff={report['checksum_diff']:.2e}")
    assert report["devices"], "expected at least one CUDA device"
    assert report["errors"] == []
    assert report["launches"] >= 100
    assert report["checksum_diff"] < 1e-3
    # No thermal collapse: sustained rate stays within 50% of the opening rate.
    assert report["rate_ratio_last_first"] > 0.5


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-s"])
    if rc == 0:
        print("SILICON-147 PASS: sustained multi-GPU decode stable (no errors, no thermal collapse)")
    raise SystemExit(rc)
