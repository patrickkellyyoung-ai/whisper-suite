"""SILICON-070 acceptance harness: AVX2/Rust CPU MoE expert executor.

Runs the Rust unit tests in atlas_core/src/moe_cpu_exec.rs via cargo
and verifies the NVRTC bridge loads live (the executor's GPU-side
counterpart).  The Rust tests themselves prove the math: SwiGLU FFNs
against an independent manual reference, AVX2-vs-scalar agreement
(incl. a randomized-length dot-product regression test for a shuffle
lane bug found during development), routed weighted sums, logits
routing parity, batch equivalence, and error cases.

Run: python tests/silicon/test_silicon_070_moe_cpu.py
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CARGO_TOML = ROOT / "atlas_core" / "Cargo.toml"
DELIVERABLE = ROOT / "atlas_core" / "src" / "moe_cpu_exec.rs"


def run_cargo() -> str:
    proc = subprocess.run(
        ["cargo", "test", "--lib", "moe_cpu_exec",
         "--manifest-path", str(CARGO_TOML)],
        cwd=ROOT, capture_output=True, text=True, timeout=1200)
    out = (proc.stdout or "") + (proc.stderr or "")
    assert proc.returncode == 0, out[-2500:]
    m = re.search(r"(\d+) passed", out)
    assert m and int(m.group(1)) >= 6, out[-1500:]
    assert "0 failed" in out, out[-1500:]
    return f"cargo moe_cpu_exec: {m.group(1)} passed"


def test_cargo_moe_cpu_exec():
    assert DELIVERABLE.is_file() and DELIVERABLE.stat().st_size > 8000
    print(" ", run_cargo())


def test_gpu_bridge_live():
    import torch
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"  bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-070 PASS: moe_cpu_exec ({len(tests)} tests) - AVX2 RAM experts")
    print("SILICON070_MOE_CPU_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
