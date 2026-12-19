"""SILICON-171 acceptance: fused QKV + Gate/Up Q8_0 projections on live Vulkan."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.fused_proj_wgsl import (  # noqa: E402
    FusedProjError, gate_up_cpu, qkv_cpu,
)
from atlas.silicon.wgpu.quant_linear import dequantize_weight_q8, quantize_weight_q8  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402

SEQ, DIM, NQ, NKV, INTER = 8, 96, 64, 32, 128


def _case(seed=171):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((SEQ, DIM)).astype(np.float32)
    wq = (rng.standard_normal((NQ, DIM)) * 0.2).astype(np.float32)
    wk = (rng.standard_normal((NKV, DIM)) * 0.2).astype(np.float32)
    wv = (rng.standard_normal((NKV, DIM)) * 0.2).astype(np.float32)
    wg = (rng.standard_normal((INTER, DIM)) * 0.2).astype(np.float32)
    wu = (rng.standard_normal((INTER, DIM)) * 0.2).astype(np.float32)
    return x, wq, wk, wv, wg, wu


def test_cpu_qkv_matches_dequantized_matmuls():
    x, wq, wk, wv, _wg, _wu = _case()
    packed = qkv_cpu(x, wq, wk, wv)
    parts = []
    for w in (wq, wk, wv):
        qpool, scales = quantize_weight_q8(w)
        parts.append(x.astype(np.float64)
                     @ dequantize_weight_q8(qpool, scales, DIM).astype(np.float64).T)
    golden = np.concatenate(parts, axis=1).astype(np.float32)
    assert packed.shape == (SEQ, NQ + 2 * NKV)
    assert float(np.max(np.abs(packed - golden))) < 1e-5


def test_cpu_gate_up_matches_manual_silu():
    x, _wq, _wk, _wv, wg, wu = _case()
    got = gate_up_cpu(x, wg, wu)
    def deq(w):
        qpool, scales = quantize_weight_q8(w)
        return dequantize_weight_q8(qpool, scales, DIM).astype(np.float64)
    gate = x.astype(np.float64) @ deq(wg).T
    up = x.astype(np.float64) @ deq(wu).T
    golden = (gate / (1.0 + np.exp(-gate)) * up).astype(np.float32)
    assert got.shape == (SEQ, INTER)
    assert float(np.max(np.abs(got - golden))) < 1e-5


def test_validation_errors():
    with pytest.raises(FusedProjError):  # dim 48 is not a multiple of 32
        qkv_cpu(np.zeros((2, 48), np.float32),
                np.zeros((4, 48), np.float32),
                np.zeros((2, 48), np.float32),
                np.zeros((2, 48), np.float32))
    with pytest.raises(FusedProjError):
        gate_up_cpu(np.zeros((2, 40), np.float32),
                    np.zeros((4, 40), np.float32),
                    np.zeros((4, 40), np.float32))


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.kernels.fused_proj_wgsl import (
    FusedGateUpProjector, FusedQkvProjector, gate_up_cpu, qkv_cpu,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rng = np.random.default_rng(171)
x = rng.standard_normal((8, 96)).astype(np.float32)
wq = (rng.standard_normal((64, 96)) * 0.2).astype(np.float32)
wk = (rng.standard_normal((32, 96)) * 0.2).astype(np.float32)
wv = (rng.standard_normal((32, 96)) * 0.2).astype(np.float32)
wg = (rng.standard_normal((128, 96)) * 0.2).astype(np.float32)
wu = (rng.standard_normal((128, 96)) * 0.2).astype(np.float32)

q, k, v = FusedQkvProjector(drv).project(x, wq, wk, wv)
packed_cpu = qkv_cpu(x, wq, wk, wv)
gpu_packed = np.concatenate([q, k, v], axis=1)
qkv_diff = float(np.max(np.abs(gpu_packed - packed_cpu)))

gu = FusedGateUpProjector(drv).project(x, wg, wu)
gu_diff = float(np.max(np.abs(gu - gate_up_cpu(x, wg, wu))))
print("@@JSON@@" + json.dumps({"device": drv.info.device,
                               "backend": drv.info.backend_type,
                               "qkv_diff": qkv_diff, "gate_up_diff": gu_diff,
                               "q_shape": list(q.shape), "k_shape": list(k.shape)}))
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


def test_gpu_fused_qkv_gateup_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    result = _run_device(nvidia[0])
    print(f"[SILICON-171] {result['device']}: qkv_diff={result['qkv_diff']:.2e} "
          f"gate_up_diff={result['gate_up_diff']:.2e}")
    assert result["qkv_diff"] < 2e-3
    assert result["gate_up_diff"] < 2e-3
    assert result["q_shape"] == [SEQ, NQ] and result["k_shape"] == [SEQ, NKV]


def test_gpu_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    result = _run_device(intel[0])
    assert result["qkv_diff"] < 2e-3
    assert result["gate_up_diff"] < 2e-3


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-171 PASS: fused QKV + Gate/Up Q8 projections match CPU on Vulkan")
    raise SystemExit(rc)
