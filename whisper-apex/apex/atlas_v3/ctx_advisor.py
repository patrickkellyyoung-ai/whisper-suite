"""Recommend a GPU KV-cache context limit from current NVIDIA free VRAM.

Run with --advise and the loaded model's KV geometry. The estimate assumes
weights are already resident, a KV cache on one GPU, and no sliding-window
discount. Reserve extra memory for runtime allocations and allocator overhead.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

MIB = 1024 * 1024


@dataclass(frozen=True)
class DeviceMemory:
    index: int
    name: str
    free_mib: int
    total_mib: int


def parse_nvidia_memory(output: str) -> list[DeviceMemory]:
    devices = {}
    for row in csv.reader(output.splitlines(), skipinitialspace=True):
        if not row:
            continue
        if len(row) != 4:
            raise ValueError(f"Unexpected nvidia-smi row: {row}")
        index, name, free, total = row
        device = DeviceMemory(int(index), name.strip(), int(free), int(total))
        if (device.index < 0 or device.index in devices or not device.name
                or not 0 <= device.free_mib <= device.total_mib or device.total_mib <= 0):
            raise ValueError(f"Invalid GPU memory reading: {row}")
        devices[device.index] = device
    if not devices:
        raise ValueError("nvidia-smi reported no NVIDIA GPUs")
    return list(devices.values())


def read_live_memory() -> list[DeviceMemory]:
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise RuntimeError("nvidia-smi is unavailable; cannot estimate context from live VRAM")
    result = subprocess.run(
        [executable, "--query-gpu=index,name,memory.free,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5,
    )
    if result.returncode:
        raise RuntimeError(f"nvidia-smi failed ({result.returncode}): {result.stderr.strip()}")
    return parse_nvidia_memory(result.stdout)


def advise_context(
    device: DeviceMemory, *, layers: int, kv_heads: int, head_dim: int,
    model_limit: int, cache_bytes: int = 2, reserve_mib: int = 512,
    concurrency: int = 1, block_tokens: int = 256,
) -> dict:
    for name, value in {
        "layers": layers, "kv_heads": kv_heads, "head_dim": head_dim, "model_limit": model_limit,
        "cache_bytes": cache_bytes, "concurrency": concurrency, "block_tokens": block_tokens,
    }.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(reserve_mib) is not int or reserve_mib < 0:
        raise ValueError("reserve_mib must be a nonnegative integer")
    if not 0 <= device.free_mib <= device.total_mib:
        raise ValueError("device free memory is invalid")
    kv_bytes = 2 * layers * kv_heads * head_dim * cache_bytes
    budget = max(0, device.free_mib - reserve_mib) * MIB
    raw_tokens = budget // (kv_bytes * concurrency)
    # Allocate whole cache blocks without exceeding device or model capacity.
    allocated_tokens = raw_tokens // block_tokens * block_tokens
    context = min(model_limit, allocated_tokens)
    return {
        "device": asdict(device), "reserve_mib": reserve_mib, "kv_bytes_per_token": kv_bytes,
        "concurrency": concurrency, "recommended_context": context,
        "limiting_factor": "model" if model_limit <= allocated_tokens else "vram",
        "usable": context > 0,
    }


def self_test() -> None:
    import unittest

    class ContextTests(unittest.TestCase):
        def test_kv_budget_and_concurrency(self):
            gpu = DeviceMemory(0, "test GPU", 2048, 4096)
            opts = dict(layers=32, kv_heads=8, head_dim=128, model_limit=32768, reserve_mib=1024)
            result = advise_context(gpu, **opts)
            self.assertEqual(result["kv_bytes_per_token"], 131072)
            self.assertEqual(result["recommended_context"], 8192)
            self.assertEqual(advise_context(gpu, concurrency=3, **opts)["recommended_context"], 2560)
            self.assertEqual(advise_context(gpu, **(opts | {"model_limit": 4097}))["recommended_context"], 4097)
            self.assertFalse(advise_context(gpu, **(opts | {"reserve_mib": 2048}))["usable"])
            with self.assertRaises(ValueError):
                advise_context(gpu, concurrency=0, **opts)

        def test_unknown_and_duplicate_readings_do_not_become_zero(self):
            for output in ("", "0, GPU, N/A, 4096", "0, GPU, 4097, 4096", "0, GPU, 0, 10\n0, GPU, 1, 10"):
                with self.subTest(output=output), self.assertRaises(ValueError):
                    parse_nvidia_memory(output)

        def test_live_gpu(self):
            devices = read_live_memory()
            for gpu in devices:
                report = advise_context(gpu, layers=32, kv_heads=8, head_dim=128, model_limit=16384)
                self.assertLessEqual(report["recommended_context"] * report["kv_bytes_per_token"],
                                     max(0, gpu.free_mib - report["reserve_mib"]) * MIB)
                print(f"GPU {gpu.index}: {gpu.free_mib} MiB free, {report['recommended_context']} advised tokens")

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContextTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    print("APEX2_079_R2_OK")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--advise", action="store_true", help="print a live-context recommendation as JSON")
    parser.add_argument("--gpu", type=int, help="NVIDIA device index; defaults to most free VRAM")
    parser.add_argument("--layers", type=int)
    parser.add_argument("--kv-heads", type=int)
    parser.add_argument("--head-dim", type=int)
    parser.add_argument("--model-limit", type=int)
    parser.add_argument("--cache-bytes", type=int, default=2)
    parser.add_argument("--reserve-mib", type=int, default=512)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--block-tokens", type=int, default=256)
    args = parser.parse_args(argv)
    if not args.advise:
        self_test()
        return 0
    if None in (args.layers, args.kv_heads, args.head_dim, args.model_limit):
        parser.error("--advise requires --layers, --kv-heads, --head-dim, and --model-limit")
    try:
        devices = read_live_memory()
        if args.gpu is None:
            device = max(devices, key=lambda item: (item.free_mib, -item.index))
        else:
            device = next((item for item in devices if item.index == args.gpu), None)
            if device is None:
                raise ValueError(f"NVIDIA device {args.gpu} was not found")
        report = advise_context(
            device, layers=args.layers, kv_heads=args.kv_heads, head_dim=args.head_dim,
            model_limit=args.model_limit, cache_bytes=args.cache_bytes, reserve_mib=args.reserve_mib,
            concurrency=args.concurrency, block_tokens=args.block_tokens,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["usable"] else 1
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Context advisor: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
