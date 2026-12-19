"""SILICON-173 acceptance: fused Q8_0 dequant+matmul on live Vulkan vs CPU golden."""
import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.quant_linear import (  # noqa: E402
    QuantLinearError, dequantize_weight_q8, from_ggml_q8_0, quantize_weight_q8,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402

M, K, N = 8, 96, 24


def _case():
    rng = np.random.default_rng(173)
    x = rng.standard_normal((M, K)).astype(np.float32)
    w = (rng.standard_normal((N, K)) * 0.3).astype(np.float32)
    return x, w


def test_quantize_roundtrip_error_bound():
    _x, w = _case()
    qpool, scales = quantize_weight_q8(w)
    back = dequantize_weight_q8(qpool, scales, K)
    # Per-element error <= scale/2 of its superblock (+ fp slack).
    err = np.abs(back - w)
    bound = np.repeat(scales / 2, 32, axis=1) + 1e-6
    assert bool(np.all(err <= bound))
    assert qpool.shape == (N, K // 4) and scales.shape == (N, K // 32)


def test_ggml_block_conversion_roundtrip():
    _x, w = _case()
    qpool, scales = quantize_weight_q8(w)
    # Re-encode into canonical GGUF Q8_0 bytes (f16 scale + int8[32] per block).
    raw = bytearray()
    deq = dequantize_weight_q8(qpool, scales, K)
    for r in range(N):
        for sb in range(K // 32):
            raw += struct.pack("<e", np.float32(scales[r, sb]))
            block = deq[r, sb * 32:(sb + 1) * 32]
            qvals = np.clip(np.rint(block / max(scales[r, sb], 1e-12)), -127, 127)
            raw += qvals.astype(np.int8).tobytes()
    qpool2, scales2 = from_ggml_q8_0(bytes(raw), N, K)
    # Scales survive as f16-rounded values; dequantized weights match closely.
    back2 = dequantize_weight_q8(qpool2, scales2, K)
    assert float(np.max(np.abs(back2 - deq))) < 1e-3
    with pytest.raises(QuantLinearError):
        from_ggml_q8_0(b"short", N, K)


def test_cpu_golden_linear():
    x, w = _case()
    qpool, scales = quantize_weight_q8(w)
    golden = (x.astype(np.float64)
              @ dequantize_weight_q8(qpool, scales, K).astype(np.float64).T)
    assert golden.shape == (M, N)
    with pytest.raises(QuantLinearError):
        quantize_weight_q8(np.zeros((4, 30), np.float32))  # k not multiple of 32


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.quant_linear import WgpuQuantLinear, quantize_weight_q8
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rng = np.random.default_rng(173)
x = rng.standard_normal((8, 96)).astype(np.float32)
w = (rng.standard_normal((24, 96)) * 0.3).astype(np.float32)
qpool, scales = quantize_weight_q8(w)
linear = WgpuQuantLinear(drv)
y = linear(x, qpool, scales)
print("@@JSON@@" + json.dumps({"device": drv.info.device,
                               "backend": drv.info.backend_type,
                               "y_checksum": float(y.sum()),
                               "y_row0": y[0].astype(float).tolist()}))
"""


def _run_device(adapter_index: int) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, "x", str(ROOT), str(adapter_index)],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("@@JSON@@"))
    return json.loads(line[len("@@JSON@@"):])


def _vulkan_picked():
    picked = {}
    for info in WgpuComputeDriver.list_adapters():
        if info.backend_type.lower() == "vulkan":
            picked.setdefault(info.device, info.index)
    return picked


def _golden():
    x, w = _case()
    qpool, scales = quantize_weight_q8(w)
    golden = (x.astype(np.float64)
              @ dequantize_weight_q8(qpool, scales, K).astype(np.float64).T)
    return golden, x, w


def test_gpu_quant_linear_matches_golden_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    golden, _x, _w = _golden()
    result = _run_device(nvidia[0])
    y0 = np.array(result["y_row0"])
    diff = float(np.max(np.abs(y0 - golden[0])))
    print(f"[SILICON-173] quant_linear {result['device']}: row0 max_diff={diff:.2e}")
    assert diff < 2e-3
    assert abs(result["y_checksum"] - float(golden.sum())) < 2e-2


def test_gpu_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    golden, _x, _w = _golden()
    result = _run_device(intel[0])
    diff = float(np.max(np.abs(np.array(result["y_row0"]) - golden[0])))
    assert diff < 2e-3


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-173 PASS: fused Q8_0 dequant+matmul matches CPU golden on Vulkan")
    raise SystemExit(rc)
