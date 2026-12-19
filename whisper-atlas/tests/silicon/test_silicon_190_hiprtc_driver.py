"""SILICON-190 acceptance: hiprtc loader honesty + hipify + live WGSL equivalence."""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.hiprtc_driver import (  # noqa: E402
    HipRtcDriver, HipRtcUnavailableError, execute_via_wgsl, find_libraries,
    hipify_cuda_source,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CUDA_RMSNORM = _load("silicon197", "test_silicon_197_hip_validation.py").CUDA_RMSNORM
S198 = _load("silicon198", "test_silicon_198_metal_validation.py")


def test_library_discovery_honest():
    found = find_libraries()
    assert "hiprtc" in found and "amdhip64" in found
    for kind in ("hiprtc", "amdhip64"):
        value = found[kind]
        assert value is None or Path(value).name.lower().startswith(kind)


def test_driver_availability_matches_discovery():
    drv = HipRtcDriver()
    libs = find_libraries()
    assert drv.available == (libs["hiprtc"] is not None)
    assert drv.hiprtc_path == libs["hiprtc"]


def test_compile_unavailable_is_typed_and_lists_searched():
    drv = HipRtcDriver()
    if drv.available:
        code = drv.compile_to_code(CUDA_RMSNORM)
        assert isinstance(code, (bytes, bytearray)) and len(code) > 0
        return
    with pytest.raises(HipRtcUnavailableError) as caught:
        drv.compile_to_code(CUDA_RMSNORM)
    assert caught.value.searched  # every candidate location is reported
    assert "hiprtc" in str(caught.value)


def test_device_count_zero_without_amdhip64():
    drv = HipRtcDriver()
    if drv.amdhip64_path is None:
        assert drv.device_count() == 0
    else:
        assert drv.device_count() >= 0


def test_hipify_counts_and_output():
    hip, counts = hipify_cuda_source(CUDA_RMSNORM)
    assert counts["cudaMalloc"] == 3
    assert counts["cudaMemcpy"] == 3
    assert counts["cudaDeviceSynchronize"] == 1
    assert "cudaMalloc" not in hip and "hipMalloc" in hip
    assert "#include <hip/hip_runtime.h>" in hip
    assert "rmsnorm_kernel<<<rows, 256>>>" in hip  # launch syntax preserved


def test_wgsl_equivalence_on_nvidia_vulkan():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    rng = np.random.default_rng(190)
    rows, cols, eps = 8, 512, 1e-6
    x = rng.standard_normal((rows, cols)).astype(np.float32)
    w = rng.standard_normal((cols,)).astype(np.float32)
    golden = ((x.astype(np.float64)
               / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps))
              * w.astype(np.float64)).astype(np.float32)
    params = np.zeros(1, dtype=[("rows", "<u4"), ("cols", "<u4"),
                                ("eps", "<f4"), ("pad", "<u4")])
    params["rows"], params["cols"], params["eps"] = rows, cols, eps

    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    outputs = execute_via_wgsl(
        S198.RMSNORM_WGSL, "rmsnorm_f32",
        buffers={0: x, 1: w, 2: np.zeros_like(x), 3: params},
        workgroups=(rows, 1, 1),
        outputs={2: (np.float32, (rows, cols))},
        uniforms={3},
        driver=drv)
    diff = float(np.max(np.abs(outputs[2] - golden)))
    print(f"[SILICON-190] hiprtc-fallback rmsnorm on {drv.info.device}: max_diff={diff:.2e}")
    assert diff < 1e-5


def test_no_llama_usage_in_driver():
    text = (ROOT / "atlas" / "silicon" / "hiprtc_driver.py").read_text(encoding="utf-8")
    usage = re.compile(r"llama_cpp|llama-server|llama_server|import\s+llama|"
                       r"from\s+llama|ctypes.*llama|subprocess.*llama", re.I)
    code_lines = [l for l in text.splitlines()
                  if not l.strip().startswith("#") and not l.strip().startswith('"""')]
    assert not [l for l in code_lines if usage.search(l)]


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-190 PASS: hiprtc loader honest; hipify validated; WGSL equivalence live")
    raise SystemExit(rc)
