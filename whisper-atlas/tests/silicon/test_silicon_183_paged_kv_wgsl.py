"""SILICON-183 acceptance: WGSL paged KV scatter/gather + Q8_0 cache on live Vulkan."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.paged_kv_wgsl import (  # noqa: E402
    PagedKvError, WgpuPagedKVCache, cpu_gather, cpu_scatter, dequantize_q8,
    quantize_q8,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402

BLOCKS, BLOCK_SIZE, HEADS, DIM = 8, 4, 2, 16
VEC = HEADS * DIM


def _tokens(n, seed=183):
    rng = np.random.default_rng(seed)
    ks = rng.standard_normal((n, VEC)).astype(np.float32)
    vs = rng.standard_normal((n, VEC)).astype(np.float32)
    return ks, vs


def test_cpu_mirrors_scatter_gather_roundtrip():
    pool = np.zeros((BLOCKS, BLOCK_SIZE, VEC), np.float32)
    ks, _vs = _tokens(10)
    table = [5, 2, 7]
    for tok in range(10):
        pool = cpu_scatter(pool, ks[tok], table[tok // BLOCK_SIZE],
                           tok % BLOCK_SIZE, BLOCK_SIZE)
    gathered = cpu_gather(pool, table, 10, BLOCK_SIZE)
    assert np.array_equal(gathered, ks)


def test_q8_roundtrip_error_bound():
    _ks, vs = _tokens(4)
    for vec in vs:
        q, scales = quantize_q8(vec)
        back = dequantize_q8(q, scales, vec.size)
        # Q8_0 per-superblock error <= scale/2 per element (plus fp32 eps).
        bound = float(np.max(scales)) / 2 + 1e-6
        assert float(np.max(np.abs(back - vec))) <= bound
    # Zero vector quantizes to all-zero codes with zero scales.
    q0, s0 = quantize_q8(np.zeros(32, np.float32))
    assert np.all(q0 == 0) and np.all(s0 == 0)
    assert np.all(dequantize_q8(q0, s0, 32) == 0)


_CHILD = r"""
import json, sys
sys.path.insert(0, sys.argv[2])
import numpy as np
from atlas.silicon.wgpu.paged_kv_wgsl import WgpuPagedKVCache, quantize_q8, dequantize_q8
from atlas.silicon.wgpu_driver import WgpuComputeDriver

idx = int(sys.argv[3])
drv = WgpuComputeDriver(adapter_index=idx)
rng = np.random.default_rng(183)
n = 10
ks = rng.standard_normal((n, 32)).astype(np.float32)
vs = rng.standard_normal((n, 32)).astype(np.float32)

cache = WgpuPagedKVCache(8, 4, 2, 16, drv)
for t in range(n):
    cache.append_token(7, ks[t], vs[t])
gk, gv = cache.gather(7)
fp_diff = float(max(np.max(np.abs(gk - ks)), np.max(np.abs(gv - vs))))

# Q8_0 path on a fresh sequence (same cache, second seq).
for t in range(n):
    cache.append_token_q8(9, ks[t], vs[t])
qk, qv = cache.gather_q8(9)
# CPU dequantize reference from the same quantizer.
ref_k = np.stack([dequantize_q8(quantize_q8(ks[t])[0], quantize_q8(ks[t])[1], 32)
                  for t in range(n)])
ref_v = np.stack([dequantize_q8(quantize_q8(vs[t])[0], quantize_q8(vs[t])[1], 32)
                  for t in range(n)])
q_diff = float(max(np.max(np.abs(qk - ref_k)), np.max(np.abs(qv - ref_v))))
print("@@JSON@@" + json.dumps({
    "device": drv.info.device, "backend": drv.info.backend_type,
    "fp_diff": fp_diff, "q8_diff_vs_cpu": q_diff,
    "table7": cache.block_table(7), "table9": cache.block_table(9),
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


def test_gpu_scatter_gather_and_q8_on_nvidia():
    picked = _vulkan_picked()
    nvidia = [i for n, i in picked.items() if "nvidia" in n.lower()]
    if not nvidia:
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    result = _run_device(nvidia[0])
    print(f"[SILICON-183] {result['device']}: {result}")
    assert result["fp_diff"] == 0.0  # exact copy semantics
    assert result["q8_diff_vs_cpu"] < 1e-5
    # 10 tokens at block_size 4 => 3 blocks allocated per sequence.
    assert len(result["table7"]) == 3 and len(result["table9"]) == 3
    assert not set(result["table7"]) & set(result["table9"])  # disjoint allocations


def test_gpu_intel_when_present():
    picked = _vulkan_picked()
    intel = [i for n, i in picked.items() if "intel" in n.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    result = _run_device(intel[0])
    assert result["fp_diff"] == 0.0
    assert result["q8_diff_vs_cpu"] < 1e-5


def test_cache_guards():
    from atlas.silicon.wgpu_driver import get_wgpu_driver
    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    cache = WgpuPagedKVCache(2, 2, 1, 8, drv)
    with pytest.raises(PagedKvError):
        for _ in range(5):
            cache.append_token(1, np.zeros(8, np.float32), np.zeros(8, np.float32))
    with pytest.raises(PagedKvError):
        WgpuPagedKVCache(0, 4, 2, 16, drv)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-183 PASS: paged KV scatter/gather + Q8_0 cache verified on Vulkan")
    raise SystemExit(rc)
