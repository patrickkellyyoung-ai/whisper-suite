"""Tests for ATLAS3-046-R2: CUDA fused SwiGLU / GeGLU kernel & launcher."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import atlas.native.runtime.cuda_swiglu as C  # noqa: E402
from atlas.native.runtime.cuda_swiglu import (  # noqa: E402
    CudaDriverError,
    CudaSwiGLUError,
    CudaUnavailableError,
    KERNEL_NAME,
    MODES,
    VEC,
    WORKGROUP,
    compile_ptx,
    cuda_source,
    grid_size,
    launch_swiglu,
    reference,
    validate,
)


# ---- reference & validation ---------------------------------------------------

def test_reference_matches_closed_forms():
    g = np.array([0.0, 1.0, -2.0], dtype=np.float32)
    u = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    sw = reference(g, u, "swiglu")
    assert sw[0] == pytest.approx(0.0)
    assert sw[1] == pytest.approx(2.0 / (1.0 + math.exp(-1.0)))
    assert sw[2] == pytest.approx(-2.0 / (1.0 + math.exp(2.0)) * 3.0)
    ge = reference(g, u, "geglu")
    expected = 0.5 * 1.0 * (1.0 + math.tanh(math.sqrt(2 / math.pi) * (1.0 + 0.044715))) * 2.0
    assert ge[1] == pytest.approx(expected)


def test_validate_accepts_shaped_float32():
    g = np.ones((2, 3), dtype=np.float32)
    assert validate(g, g.copy(), "swiglu") == 6
    assert validate(g, g.copy(), "geglu") == 6


def test_validate_rejects_unknown_mode():
    a = np.zeros(4, dtype=np.float32)
    with pytest.raises(CudaSwiGLUError):
        validate(a, a.copy(), "relu")


def test_validate_rejects_shape_mismatch_and_empty():
    with pytest.raises(CudaSwiGLUError):
        validate(np.zeros(4, dtype=np.float32), np.zeros(5, dtype=np.float32), "swiglu")
    with pytest.raises(CudaSwiGLUError):
        validate(np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), "swiglu")


def test_validate_rejects_wrong_dtype_and_non_finite():
    with pytest.raises(CudaSwiGLUError):
        validate(np.zeros(4, dtype=np.float64), np.zeros(4, dtype=np.float32), "swiglu")
    for bad in (np.nan, np.inf, -np.inf):
        g = np.zeros(4, dtype=np.float32)
        g[1] = bad
        with pytest.raises(CudaSwiGLUError):
            validate(g, np.zeros(4, dtype=np.float32), "swiglu")


def test_validate_rejects_non_arrays():
    with pytest.raises(CudaSwiGLUError):
        validate([0.0, 1.0], np.zeros(2, dtype=np.float32), "swiglu")


# ---- grid sizing ---------------------------------------------------------------

@pytest.mark.parametrize("n,block,expected", [
    (0, 256, 0),
    (1, 256, 1),
    (255, 256, 1),
    (256, 256, 1),
    (257, 256, 2),
    (1000, 256, 4),
    (1000, 128, 8),
])
def test_grid_size_rounds_up(n, block, expected):
    assert grid_size(n, block) == expected


def test_grid_size_rejects_bad_arguments():
    with pytest.raises(CudaSwiGLUError):
        grid_size(10, 0)
    with pytest.raises(CudaSwiGLUError):
        grid_size(-1, 256)


# ---- CUDA source contract -------------------------------------------------------

def test_cuda_source_declares_vectorised_kernel_and_activations():
    src = cuda_source()
    assert 'extern "C" __global__ void swiglu_kernel(' in src
    assert "__device__ __forceinline__ float silu_f(" in src
    assert "__device__ __forceinline__ float gelu_tanh_f(" in src
    assert "__device__ __forceinline__ float swiglu_act(" in src
    assert "const float4* __restrict__ gate" not in src  # pointers are float*, vectorised via casts
    assert "const float4* gate4 = reinterpret_cast<const float4*>(gate);" in src
    assert "float4* out4 = reinterpret_cast<float4*>(out);" in src
    assert "gate4[i]" in src and "out4[i] = r;" in src
    assert "int n," in src and "int mode)" in src
    assert KERNEL_NAME == "swiglu_kernel"
    assert VEC == 4


def test_cuda_source_has_grid_stride_and_scalar_tail():
    src = cuda_source()
    assert "const int tid = blockIdx.x * blockDim.x + threadIdx.x;" in src
    assert "const int stride = gridDim.x * blockDim.x;" in src
    assert "const int vec_n = n >> 2;" in src
    assert "for (int i = tid; i < vec_n; i += stride)" in src
    assert "for (int i = (vec_n << 2) + tid; i < n; i += stride)" in src


def test_cuda_source_saturation_clamps_and_constants():
    src = cuda_source()
    assert "if (x < -40.0f)" in src
    assert "if (x > 10.0f)" in src
    assert "if (x < -10.0f)" in src
    assert "__expf(-x)" in src
    assert "tanhf(c * (x + 0.044715f * x * x * x))" in src
    assert "0.7978845608028654f" in src
    assert "return (mode == 0) ? silu_f(x) : gelu_tanh_f(x);" in src


def test_cuda_source_is_balanced_and_clean():
    src = cuda_source()
    assert src.count("{") == src.count("}")
    assert src.count("(") == src.count(")")
    low = src.lower()
    assert "llama" not in low
    assert "subprocess" not in low
    assert "printf" not in low


# ---- fake driver harness --------------------------------------------------------

class FakeDriver:
    """In-process stand-in for CudaDriver that simulates kernel output in numpy."""

    def __init__(self):
        self.next_ptr = 1000
        self.mem = {}
        self.loaded = []
        self.functions = []
        self.launches = []
        self.freed = []

    def load_module(self, ptx):
        self.loaded.append(ptx)
        return "module"

    def function(self, module, name):
        self.functions.append((module, name))
        return "fn:" + name

    def alloc(self, nbytes):
        ptr = self.next_ptr
        self.next_ptr += 1
        self.mem[ptr] = bytearray(nbytes)
        return ptr

    def copy_h2d(self, ptr, data):
        self.mem[ptr][:] = data

    def copy_d2h(self, ptr, nbytes):
        return bytes(self.mem[ptr][:nbytes])

    def free(self, ptr):
        self.freed.append(ptr)
        self.mem.pop(ptr, None)

    def launch(self, fn, blocks, block, gate_ptr, up_ptr, out_ptr, n, mode):
        self.launches.append({
            "fn": fn, "blocks": blocks, "block": block, "n": n, "mode": mode,
            "gate_ptr": gate_ptr, "up_ptr": up_ptr, "out_ptr": out_ptr,
        })
        g = np.frombuffer(bytes(self.mem[gate_ptr][:n * 4]), dtype=np.float32)
        u = np.frombuffer(bytes(self.mem[up_ptr][:n * 4]), dtype=np.float32)
        if mode == MODES["swiglu"]:
            with np.errstate(over="ignore"):
                silu = np.where(g < -40.0, np.float32(0.0), g / (np.float32(1.0) + np.exp(-g)))
            act = silu
        else:
            c = np.float32(0.7978845608028654)
            inner = np.float32(0.5) * g * (np.float32(1.0) + np.tanh(c * (g + np.float32(0.044715) * g ** 3)))
            act = np.where(g > 10.0, g, np.where(g < -10.0, np.float32(0.0), inner))
        out = (act * u).astype(np.float32)
        self.mem[out_ptr][:] = out.tobytes()


def make_kernel():
    drv = FakeDriver()
    kernel = C.CudaSwiGLUKernel(compiler=lambda src, arch=None: b"// fake ptx", driver=drv)
    return kernel, drv


# ---- launcher end-to-end with fake driver ----------------------------------------

def test_kernel_compiles_and_loads_symbol_in_constructor():
    kernel, drv = make_kernel()
    assert drv.loaded == [b"// fake ptx"]
    assert drv.functions == [("module", "swiglu_kernel")]


def test_kernel_matches_reference_swiglu_and_geglu():
    kernel, drv = make_kernel()
    rng = np.random.default_rng(4)
    for mode in ("swiglu", "geglu"):
        g = (rng.standard_normal(1000) * 2.0).astype(np.float32)
        u = rng.standard_normal(1000).astype(np.float32)
        got = kernel(g, u, mode)
        want = reference(g, u, mode).astype(np.float32)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


def test_kernel_launch_geometry_and_buffers():
    kernel, drv = make_kernel()
    g = np.ones(1000, dtype=np.float32)
    kernel(g, g.copy(), "swiglu")
    call = drv.launches[-1]
    assert call["fn"] == "fn:swiglu_kernel"
    assert call["blocks"] == 4  # ceil(1000 / 256)
    assert call["block"] == WORKGROUP
    assert call["n"] == 1000
    assert call["mode"] == 0
    assert len(drv.freed) == 3
    assert drv.mem == {}


def test_kernel_tail_elements_and_2d_shape_preserved():
    kernel, drv = make_kernel()
    rng = np.random.default_rng(7)
    g = (rng.standard_normal((4, 259)) * 1.5).astype(np.float32)  # 1036 elems, 259 % 4 == 3
    u = rng.standard_normal((4, 259)).astype(np.float32)
    got = kernel(g, u, "geglu")
    assert got.shape == (4, 259)
    assert drv.launches[-1]["n"] == 1036
    np.testing.assert_allclose(got, reference(g, u, "geglu").astype(np.float32), rtol=1e-5, atol=1e-5)


def test_kernel_saturation_clamps_in_simulated_execution():
    kernel, _ = make_kernel()
    g = np.array([-60.0, 30.0, 50.0, -50.0], dtype=np.float32)
    u = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    sw = kernel(g, u, "swiglu")
    assert float(sw[0]) == 0.0
    assert float(sw[1]) == pytest.approx(90.0, rel=1e-6)
    ge = kernel(g, u, "geglu")
    assert float(ge[2]) == pytest.approx(200.0, rel=1e-6)
    assert float(ge[3]) == 0.0


def test_kernel_rejects_bad_inputs_before_touching_driver():
    kernel, drv = make_kernel()
    g = np.zeros(4, dtype=np.float32)
    with pytest.raises(CudaSwiGLUError):
        kernel(g, g.copy(), "nope")
    with pytest.raises(CudaSwiGLUError):
        kernel(g, np.zeros(5, dtype=np.float32), "swiglu")
    assert drv.launches == []
    assert drv.mem == {}


def test_kernel_frees_buffers_when_launch_fails():
    kernel, drv = make_kernel()

    def boom(*args, **kwargs):
        raise CudaDriverError("cuLaunchKernel failed with CUDA status 700")

    drv.launch = boom
    with pytest.raises(CudaDriverError):
        kernel(np.ones(8, dtype=np.float32), np.ones(8, dtype=np.float32), "swiglu")
    assert len(drv.freed) == 3
    assert drv.mem == {}


def test_empty_ptx_is_rejected():
    with pytest.raises(CudaUnavailableError):
        C.CudaSwiGLUKernel(compiler=lambda src, arch=None: b"", driver=FakeDriver())


# ---- launch_swiglu ---------------------------------------------------------------

class MarkerKernel:
    def __init__(self):
        self.calls = []

    def __call__(self, gate, up, mode):
        self.calls.append((gate.copy(), up.copy(), mode))
        return np.full(gate.shape, 7.0, dtype=np.float32)


def test_launch_swiglu_validates_then_uses_injected_kernel():
    marker = MarkerKernel()
    g = np.ones((2, 4), dtype=np.float32)
    out = launch_swiglu(g, g.copy(), "geglu", kernel=marker)
    assert out.shape == (2, 4) and np.all(out == 7.0)
    assert len(marker.calls) == 1 and marker.calls[0][2] == "geglu"


def test_launch_swiglu_rejects_bad_inputs_before_calling_kernel():
    marker = MarkerKernel()
    g = np.ones(4, dtype=np.float32)
    with pytest.raises(CudaSwiGLUError):
        launch_swiglu(g, g.copy(), "relu", kernel=marker)
    with pytest.raises(CudaSwiGLUError):
        launch_swiglu(g, np.ones(3, dtype=np.float32), "swiglu", kernel=marker)
    assert marker.calls == []


# ---- offline compiler/driver error paths ------------------------------------------

def test_compile_ptx_reports_missing_nvrtc_or_compiles_cleanly():
    try:
        ptx = compile_ptx(cuda_source())
    except CudaUnavailableError as exc:
        assert "NVRTC" in str(exc)
        return
    assert isinstance(ptx, (bytes, bytearray))
    assert len(ptx) > 0
    assert b".version" in ptx


def test_driver_missing_library_raises_unavailable(monkeypatch):
    monkeypatch.setattr(C, "_find_library", lambda names: None)
    with pytest.raises(CudaUnavailableError):
        C.CudaDriver()


def test_driver_check_raises_on_nonzero_status():
    drv = object.__new__(C.CudaDriver)
    with pytest.raises(CudaDriverError):
        drv._check(700, "cuLaunchKernel")


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-046-R2 PASS")
    raise SystemExit(code)
