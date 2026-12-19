"""SILICON-184 acceptance: WGSL DeltaNet/GLA shader vs CPU mirrors on live Vulkan."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.deltanet_wgsl import (  # noqa: E402
    DeltaNetError, cpu_gla,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402


def _inputs(seq=6, dim=16, dim_v=8, seed=184):
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((seq, dim)).astype(np.float32)
    k = rng.standard_normal((seq, dim)).astype(np.float32)
    v = rng.standard_normal((seq, dim_v)).astype(np.float32)
    return q, k, v


def test_cpu_gla_matches_transformer_block_reference():
    torch = pytest.importorskip("torch")
    from atlas.silicon.transformer_block import (
        BlockConfig, LinearAttnState, _linear_attention,
    )
    q, k, v = _inputs()
    cfg = BlockConfig(hidden=16, n_heads=1, n_kv_heads=1, intermediate=16,
                      linear_decay=0.9)
    state = LinearAttnState()
    ref = _linear_attention(
        torch.from_numpy(q)[None], torch.from_numpy(k)[None],
        torch.from_numpy(v)[None], cfg, state, 0)[0].numpy()
    got, cpu_state = cpu_gla(q, k, v, mode=0, decay=0.9)
    assert float(np.max(np.abs(got - ref))) < 1e-5
    # State carried by the reference matches the mirror's final state.
    assert float(np.max(np.abs(cpu_state - state.s[0].numpy()))) < 1e-5


def test_cpu_delta_mode_semantics():
    q, k, v = _inputs(seq=4, dim=8, dim_v=8, seed=3)
    out, state = cpu_gla(q, k, v, mode=1, beta=0.5, decay=1.0)
    assert out.shape == (4, 8) and state.shape == (8, 8)
    # beta=0 => state never updates from zero init, outputs are zero.
    out0, s0 = cpu_gla(q, k, v, mode=1, beta=0.0, decay=1.0)
    assert float(np.max(np.abs(s0))) == 0.0
    assert float(np.max(np.abs(out0))) == 0.0
    with pytest.raises(DeltaNetError):
        cpu_gla(q, k, v, mode=2)
    with pytest.raises(DeltaNetError):
        cpu_gla(q, k, v, mode=1, beta=1.5)
    with pytest.raises(DeltaNetError):
        cpu_gla(q, k, v, decay=0.0)


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.kernels.deltanet_wgsl import GatedLinearAttention, cpu_gla
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rng = np.random.default_rng(184)
q = rng.standard_normal((6, 16)).astype(np.float32)
k = rng.standard_normal((6, 16)).astype(np.float32)
v = rng.standard_normal((6, 8)).astype(np.float32)

results = {}
for mode, beta, decay in ((0, 1.0, 0.9), (1, 0.7, 1.0)):
    attn = GatedLinearAttention(drv, mode=mode, beta=beta, decay=decay)
    got = attn.run(q, k, v)
    # Delta feedback amplifies FP32-vs-FP64 rounding; mode 1 compares
    # against the float32-accumulation mirror (like-for-like).
    acc = np.float32 if mode == 1 else np.float64
    want, want_state = cpu_gla(q, k, v, mode=mode, beta=beta, decay=decay,
                               acc_dtype=acc)
    results[f"mode{mode}"] = {
        "diff": float(np.max(np.abs(got - want))),
        "state_diff": float(np.max(np.abs(attn.state - want_state))),
    }
# Persistent state across run() calls (decode-style continuation).
attn = GatedLinearAttention(drv, mode=0, decay=0.95)
first = attn.run(q[:3], k[:3], v[:3])
second = attn.run(q[3:], k[3:], v[3:])
whole, _s = cpu_gla(q, k, v, mode=0, decay=0.95)
split = np.concatenate([first, second], axis=0)
results["split_vs_whole_diff"] = float(np.max(np.abs(split - whole)))
print("@@JSON@@" + json.dumps({"device": drv.info.device,
                               "backend": drv.info.backend_type,
                               "legs": results}))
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


def test_gpu_gla_and_delta_match_cpu_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    result = _run_device(nvidia[0])
    legs = result["legs"]
    print(f"[SILICON-184] {result['device']}: {legs}")
    assert legs["mode0"]["diff"] < 1e-4
    # Delta feedback loop vs float32 mirror: looser bound, still tight.
    assert legs["mode1"]["diff"] < 2e-3
    assert legs["mode0"]["state_diff"] < 1e-4
    assert legs["mode1"]["state_diff"] < 2e-3
    assert legs["split_vs_whole_diff"] < 1e-4


def test_gpu_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    result = _run_device(intel[0])
    assert result["legs"]["mode0"]["diff"] < 1e-4
    assert result["legs"]["mode1"]["diff"] < 2e-3


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-184 PASS: DeltaNet/GLA WGSL shader matches CPU mirrors on live Vulkan")
    raise SystemExit(rc)
