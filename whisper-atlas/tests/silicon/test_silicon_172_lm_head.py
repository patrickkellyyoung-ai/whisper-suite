"""SILICON-172 acceptance: fused Q8 LM-head + top-k argmax on live Vulkan."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.lm_head_wgsl import (  # noqa: E402
    LmHeadError, lm_head_cpu,
)
from atlas.silicon.wgpu.quant_linear import quantize_weight_q8  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402

SEQ, DIM, VOCAB = 6, 96, 320


def _case():
    rng = np.random.default_rng(172)
    hidden = rng.standard_normal((SEQ, DIM)).astype(np.float32)
    weights = (rng.standard_normal((VOCAB, DIM)) * 0.2).astype(np.float32)
    return hidden, weights


def test_cpu_mirror_topk_semantics():
    hidden, weights = _case()
    qpool, scales = quantize_weight_q8(weights)
    logits, ids, vals = lm_head_cpu(hidden, qpool, scales, top_k=8)
    assert logits.shape == (SEQ, VOCAB) and ids.shape == (SEQ, 8)
    # Values are descending per row and match the argmax ordering.
    assert bool(np.all(np.diff(vals, axis=1) <= 1e-6))
    assert np.array_equal(ids[:, 0], np.argmax(logits, axis=1))
    for r in range(SEQ):
        assert np.allclose(vals[r], logits[r, ids[r]], atol=0)


def test_cpu_validation():
    hidden, weights = _case()
    qpool, scales = quantize_weight_q8(weights)
    with pytest.raises(LmHeadError):
        lm_head_cpu(hidden, qpool, scales, top_k=0)
    with pytest.raises(LmHeadError):
        lm_head_cpu(hidden, qpool, scales, top_k=17)
    with pytest.raises(LmHeadError):
        lm_head_cpu(hidden, qpool, scales, top_k=VOCAB + 1)
    with pytest.raises(LmHeadError):
        lm_head_cpu(hidden[:, :95], qpool, scales, top_k=4)


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.kernels.lm_head_wgsl import WgpuLmHead
from atlas.silicon.wgpu.quant_linear import quantize_weight_q8
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rng = np.random.default_rng(172)
hidden = rng.standard_normal((6, 96)).astype(np.float32)
weights = (rng.standard_normal((320, 96)) * 0.2).astype(np.float32)
qpool, scales = quantize_weight_q8(weights)
head = WgpuLmHead(drv)
ids, vals, logits = head.project(hidden, qpool, scales, top_k=8)
print("@@JSON@@" + json.dumps({
    "device": drv.info.device, "backend": drv.info.backend_type,
    "ids": ids.astype(int).tolist(), "vals": vals.astype(float).tolist(),
    "logits_checksum": float(logits.sum()),
}))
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


def test_gpu_topk_matches_cpu_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    hidden, weights = _case()
    qpool, scales = quantize_weight_q8(weights)
    _logits, cpu_ids, cpu_vals = lm_head_cpu(hidden, qpool, scales, top_k=8)
    result = _run_device(nvidia[0])
    assert result["ids"] == cpu_ids.astype(int).tolist()
    diff = float(np.max(np.abs(np.array(result["vals"]) - cpu_vals)))
    print(f"[SILICON-172] lm_head {result['device']}: topk vals max_diff={diff:.2e}")
    assert diff < 1e-3


def test_gpu_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    hidden, weights = _case()
    qpool, scales = quantize_weight_q8(weights)
    _logits, cpu_ids, _vals = lm_head_cpu(hidden, qpool, scales, top_k=8)
    result = _run_device(intel[0])
    assert result["ids"] == cpu_ids.astype(int).tolist()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-172 PASS: quantized LM-head + top-k argmax matches CPU on Vulkan")
    raise SystemExit(rc)
