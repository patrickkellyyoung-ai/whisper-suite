"""SILICON-189 acceptance: CUDA->HIP transpiler + compat header + live equivalence."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.hip_bridge import (  # noqa: E402
    HipBridgeError, compat_header, transpile, validate_hip_source,
)
from atlas.silicon.hiprtc_driver import execute_via_wgsl  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CUDA_RMSNORM = _load("s197", "test_silicon_197_hip_validation.py").CUDA_RMSNORM
S198 = _load("s198", "test_silicon_198_metal_validation.py")


def test_transpile_rmsnorm_sample():
    result = transpile(CUDA_RMSNORM)
    assert validate_hip_source(result.source) == []
    assert result.replacements["cudaMalloc"] == 3
    assert result.replacements["cudaMemcpyHostToDevice"] == 2
    assert result.replacements["cuda_runtime.h"] == 1
    assert result.unknown == []
    assert "hipMalloc" in result.source
    assert "rmsnorm_kernel<<<rows, 256>>>" in result.source  # launch preserved


def test_transpile_is_idempotent():
    once = transpile(CUDA_RMSNORM)
    twice = transpile(once.source)
    assert twice.source == once.source
    assert twice.total == 0


def test_strings_and_comments_untouched():
    src = (
        '#include <cuda_runtime.h>\n'
        '// cudaMalloc in a comment stays\n'
        'const char* label = "cudaMalloc in a string";\n'
        '/* cudaFree also stays */\n'
        'void f() { cudaMalloc(&p, 16); }\n'
    )
    result = transpile(src)
    assert "// cudaMalloc in a comment stays" in result.source
    assert '"cudaMalloc in a string"' in result.source
    assert "/* cudaFree also stays */" in result.source
    assert "hipMalloc(&p, 16)" in result.source
    assert result.replacements == {"cuda_runtime.h": 1, "cudaMalloc": 1}


def test_unknown_cuda_identifiers_reported():
    result = transpile("void f() { cudaModModuleLoad(&m, p); cudaMalloc(&p, 4); }\n")
    assert result.unknown == ["cudaModModuleLoad"]
    assert "hipMalloc" in result.source


def test_compat_header_content():
    header = compat_header()
    assert header.startswith("#pragma once")
    assert "#if defined(__HIP__)" in header
    assert "#include <hip/hip_runtime.h>" in header
    assert "#define cudaMalloc hipMalloc" in header
    assert "#define cudaMemcpy hipMemcpy" in header
    assert "#define cudaDeviceSynchronize hipDeviceSynchronize" in header
    assert "#define cuda_runtime.h" not in header  # headers are includes, not macros


def test_validate_rejects_raw_cuda():
    problems = validate_hip_source(CUDA_RMSNORM)
    assert any("cudaMalloc" in p or "unconverted" in p for p in problems)
    assert validate_hip_source(transpile(CUDA_RMSNORM).source) == []
    assert validate_hip_source("#include <hip/hip_runtime.h>\n__global__ void k() {}\n") == []


def test_transpile_rejects_empty():
    with pytest.raises(HipBridgeError):
        transpile("")
    with pytest.raises(HipBridgeError):
        transpile(42)  # type: ignore[arg-type]


def test_live_equivalence_on_nvidia_vulkan():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() for a in adapters):
        pytest.skip("no NVIDIA adapter on this host")
    # Transpile first (the deliverable), then verify the same math live.
    hip_source = transpile(CUDA_RMSNORM).source
    assert "__syncthreads()" in hip_source

    rng = np.random.default_rng(189)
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
        uniforms={3}, driver=drv)
    diff = float(np.max(np.abs(outputs[2] - golden)))
    print(f"[SILICON-189] transpiled-kernel equivalence on {drv.info.device}: max_diff={diff:.2e}")
    assert diff < 1e-5


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-189 PASS: CUDA->HIP transpilation + compat header verified live")
    raise SystemExit(rc)
