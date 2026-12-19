"""SILICON-178 acceptance: WGSL RoPE (NeoX/Normal/YaRN/MRoPE) vs CPU mirrors on Vulkan."""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.rope_wgsl import (  # noqa: E402
    RopeError, cpu_rope, yarn_correction_range,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402


def _inputs(heads=2, seq=5, dim=32, seed=178):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((heads, seq, dim)).astype(np.float32)
    pos = np.arange(seq, dtype=np.float32)
    pos3 = np.stack([pos, pos * 2, np.zeros_like(pos)], axis=1)
    return x, pos, pos3


def test_cpu_neox_matches_transformer_block_apply_rope():
    torch = pytest.importorskip("torch")
    from atlas.silicon.transformer_block import apply_rope
    x, pos, _p3 = _inputs()
    ref = apply_rope(torch.from_numpy(x), torch.from_numpy(pos), 10000.0).numpy()
    got = cpu_rope(x, pos, style="neox", theta=10000.0)
    assert float(np.max(np.abs(got - ref))) < 1e-5


def test_cpu_styles_differ_and_preserve_norms():
    x, pos, pos3 = _inputs()
    base = cpu_rope(x, pos, style="neox")
    normal = cpu_rope(x, pos, style="normal")
    assert not np.allclose(base, normal, atol=1e-3)
    # RoPE is orthogonal per pair: L2 norm over dim is preserved.
    for out in (base, normal):
        assert np.allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1),
                           atol=1e-4)
    low, high = yarn_correction_range(32, 10000.0, 2048)
    yarn = cpu_rope(x, pos, style="yarn", factor=4.0,
                    yarn_low=float(low), yarn_high=float(high))
    assert yarn.shape == x.shape
    mrope = cpu_rope(x, pos3, style="mrope", mrope_sections=(8, 4, 4))
    assert mrope.shape == x.shape


def test_cpu_validation_errors():
    x, pos, _p3 = _inputs()
    with pytest.raises(RopeError):
        cpu_rope(x, pos, style="circular")
    with pytest.raises(RopeError):
        cpu_rope(x[:, :, :31], pos[:5])  # odd dim path via wrong slice shape below
    with pytest.raises(RopeError):
        cpu_rope(x, pos, style="mrope")  # needs [seq, 3]
    with pytest.raises(RopeError):
        cpu_rope(x, pos, theta=0.0)


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.kernels.rope_wgsl import GpuRope, cpu_rope, yarn_correction_range
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rope = GpuRope(drv)
rng = np.random.default_rng(178)
x = rng.standard_normal((2, 5, 32)).astype(np.float32)
pos = np.arange(5, dtype=np.float32)
pos3 = np.stack([pos, pos * 2, np.zeros_like(pos)], axis=1)
low, high = yarn_correction_range(32, 10000.0, 2048)
cases = {
    "neox": dict(positions=pos, style="neox"),
    "normal": dict(positions=pos, style="normal"),
    "yarn": dict(positions=pos, style="yarn", factor=4.0,
                 yarn_low=float(low), yarn_high=float(high)),
    "mrope": dict(positions=pos3, style="mrope", mrope_sections=(8, 4, 4)),
}
legs = {}
for name, kw in cases.items():
    got = rope.apply(x, **kw)
    want = cpu_rope(x, kw.pop("positions"), **kw)
    legs[name] = float(np.max(np.abs(got - want)))
print("@@JSON@@" + json.dumps({"device": drv.info.device,
                               "backend": drv.info.backend_type, "legs": legs}))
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


def test_gpu_rope_all_styles_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    result = _run_device(nvidia[0])
    print(f"[SILICON-178] {result['device']}: {result['legs']}")
    for style, diff in result["legs"].items():
        assert diff < 1e-4, (style, diff)


def test_gpu_rope_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    result = _run_device(intel[0])
    for style, diff in result["legs"].items():
        assert diff < 1e-4, (style, diff)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-178 PASS: RoPE NeoX/Normal/YaRN/MRoPE WGSL matches CPU on Vulkan")
    raise SystemExit(rc)
