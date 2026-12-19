"""SILICON-001 acceptance: NVRTC PTX disk cache w/ arch+version invalidation & stats.

Run: python tests/silicon/test_silicon_001_ptx_cache.py
"""
from __future__ import annotations

import ctypes
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.ptx_cache import PtxCache, default_fingerprint, parse_ptx_target  # noqa: E402

ADD_CU = r"""
extern "C" __global__ void atlas_add_f32(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
"""

FAKE_PTX_86 = b".version 8.3\n.target sm_86\n.address_size 64\n.visible .entry x() {}\n"
FAKE_PTX_80 = b".version 8.3\n.target sm_80\n.address_size 64\n.visible .entry x() {}\n"


def live_arch(idx=0):
    major, minor = torch.cuda.get_device_capability(idx)
    return f"compute_{major}{minor}"


def fake_compiler_factory(calls):
    def compile_fn(source, arch):
        calls.append((source, arch))
        return FAKE_PTX_86 if arch == "compute_86" else FAKE_PTX_80
    return compile_fn


def test_miss_then_store_then_hit():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        calls = []
        ptx1, hit1 = cache.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        assert not hit1 and len(calls) == 1
        ptx2, hit2 = cache.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        assert hit2 and ptx2 == ptx1 and len(calls) == 1  # compiler not re-invoked
        st = cache.stats
        assert st["hits"] == 1 and st["misses"] == 1 and st["stores"] == 1
        assert st["validations"] == 1


def test_arch_separation_and_invalidation():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        calls = []
        cache.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        cache.compile(ADD_CU, "compute_80", fake_compiler_factory(calls))
        assert len(calls) == 2  # different arch => different entry
        assert cache.stats_dict()["entries"] == 2
        # tamper sidecar arch on the 86 entry -> next get invalidates
        key86 = cache.cache_key(ADD_CU, "compute_86")
        meta_path = Path(td) / f"{key86}.json"
        meta = json.loads(meta_path.read_text())
        meta["arch"] = "compute_80"
        meta_path.write_text(json.dumps(meta))
        assert cache.get(ADD_CU, "compute_86") is None
        assert cache.stats["invalidations"] >= 1
        assert not meta_path.exists()


def test_corruption_detected_and_invalidated():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        calls = []
        ptx, _ = cache.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        key = cache.cache_key(ADD_CU, "compute_86")
        ptx_path = Path(td) / f"{key}.ptx"
        raw = bytearray(ptx_path.read_bytes())
        raw[10] ^= 0xFF
        ptx_path.write_bytes(bytes(raw))
        assert cache.get(ADD_CU, "compute_86") is None
        assert cache.stats["invalidations"] == 1
        # recompiles cleanly afterwards
        ptx2, hit = cache.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        assert not hit and ptx2 == ptx


def test_fingerprint_version_invalidation():
    with tempfile.TemporaryDirectory() as td:
        c1 = PtxCache(td, fingerprint="nvrtc64_120_0|torch-2.6")
        calls = []
        c1.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        # simulate toolchain upgrade: same dir, new fingerprint
        c2 = PtxCache(td, fingerprint="nvrtc64_124_0|torch-2.7")
        # new fingerprint => new key => miss; prune sweeps the stale entry
        assert c2.get(ADD_CU, "compute_86") is None
        assert c2.prune() == 1
        assert c2.stats["invalidations"] >= 1
        ptx, hit = c2.compile(ADD_CU, "compute_86", fake_compiler_factory(calls))
        assert not hit and len(calls) == 2


def test_put_rejects_target_mismatch():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        try:
            cache.put(ADD_CU, "compute_86", FAKE_PTX_80)
        except ValueError as e:
            assert "target" in str(e)
        else:
            raise AssertionError("expected ValueError for PTX target/arch mismatch")


def test_lru_eviction_by_bytes():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, max_bytes=10**9, max_entries=2, fingerprint="fp1")
        srcs = [ADD_CU + f"// v{i}\n" for i in range(3)]
        cache.put(srcs[0], "compute_86", FAKE_PTX_86)
        time.sleep(0.01)
        cache.put(srcs[1], "compute_86", FAKE_PTX_86)
        time.sleep(0.01)
        # touch srcs[0] so srcs[1] becomes LRU victim
        assert cache.get(srcs[0], "compute_86") is not None
        cache.put(srcs[2], "compute_86", FAKE_PTX_86)
        assert cache.stats_dict()["entries"] == 2
        assert cache.get(srcs[1], "compute_86") is None
        assert cache.get(srcs[0], "compute_86") is not None
        assert cache.stats["evictions"] == 1


def test_prune_removes_orphans_and_corrupt():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        cache.put(ADD_CU, "compute_86", FAKE_PTX_86)
        # orphan ptx without sidecar + corrupt sidecar pair
        Path(td, "orphan.ptx").write_bytes(b"junk")
        key = cache.cache_key(ADD_CU, "compute_80")
        Path(td, f"{key}.ptx").write_bytes(FAKE_PTX_80)
        Path(td, f"{key}.json").write_text("{not json")
        removed = cache.prune()
        assert removed == 2, removed
        assert cache.get(ADD_CU, "compute_86") is not None  # good entry survives


def test_atomic_no_tmp_leftovers():
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td, fingerprint="fp1")
        cache.put(ADD_CU, "compute_86", FAKE_PTX_86)
        leftovers = [p.name for p in Path(td).iterdir() if ".tmp" in p.name]
        assert leftovers == [], leftovers


def test_default_fingerprint_names_dll():
    fp = default_fingerprint()
    assert "nvrtc" in fp and "torch-" in fp, fp


def test_live_compile_cache_and_launch_all_gpus():
    assert torch.cuda.is_available()
    with tempfile.TemporaryDirectory() as td:
        cache = PtxCache(td)
        for dev_idx in range(torch.cuda.device_count()):
            arch = live_arch(dev_idx)
            ptx, hit = cache.compile_with_driver(ADD_CU, arch)
            assert parse_ptx_target(ptx) == arch.replace("compute_", "sm_", 1)
            ptx2, hit2 = cache.compile_with_driver(ADD_CU, arch)
            assert hit2 and ptx2 == ptx
            # launch the cached PTX through the driver bridge
            from atlas.silicon.nvrtc_driver import get_driver
            drv = get_driver()
            torch.cuda.set_device(dev_idx)
            _ = torch.empty(1, device=f"cuda:{dev_idx}")  # establish CUDA context
            mod = ctypes.c_void_p()
            drv._check_cuda(drv.cuda.cuModuleLoadData(ctypes.byref(mod), ptx), "cuModuleLoadData")
            fn = ctypes.c_void_p()
            drv._check_cuda(
                drv.cuda.cuModuleGetFunction(ctypes.byref(fn), mod, b"atlas_add_f32"),
                "cuModuleGetFunction")
            n = 50000
            a = torch.randn(n, device=f"cuda:{dev_idx}")
            b = torch.randn(n, device=f"cuda:{dev_idx}")
            c = torch.empty_like(a)
            block = 256
            drv.launch(fn, grid=(-(-n // block), 1, 1), block=(block, 1, 1),
                       args=[a, b, c, ctypes.c_int32(n)],
                       stream_ptr=torch.cuda.current_stream(dev_idx).cuda_stream)
            torch.cuda.synchronize(dev_idx)
            assert (c - (a + b)).abs().max().item() < 1e-5
        st = cache.stats_dict()
        assert st["hits"] >= torch.cuda.device_count() and st["stores"] >= 1, st
        print(f"  live PTX cache stats: {st}")


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s)")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-001 PASS: PTX cache ({len(tests)} tests)")
    print("SILICON001_PTX_CACHE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
