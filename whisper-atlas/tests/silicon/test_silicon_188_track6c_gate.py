"""SILICON-188: Track 6C WGSL Transformer & Attention Gate QA.

Gate criteria for the Track 6C building blocks, all on live hardware:

1. **Engine parity** — ``AtlasPureSiliconEngine`` rmsnorm +
   elementwise_add agree with the NumPy FP64 golden on every
   available backend (cuda / wgpu / cpu here; hip/metal honestly
   report unavailable on this host). Cross-backend outputs agree
   pairwise within FP32 tolerance.
2. **Attention contract** — a WGSL single-head scaled-dot-product
   attention kernel (workgroup softmax, ``kv <= 256``, ``dim <= 64``)
   executed via the universal wgpu bridge matches the NumPy golden
   on NVIDIA Vulkan (and Intel Vulkan when present), including the
   ``kv == 1`` degenerate case (softmax = identity).
3. **Matmul contract** — a naive WGSL matmul matches NumPy on the
   same devices.

Invalid shapes are rejected by host-side guards before dispatch.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.engine import AtlasPureSiliconEngine, EngineError  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402

ATTENTION_WGSL = r"""
struct Params {
    rows: u32,
    kv: u32,
    dim: u32,
    scale: f32,
};

@group(0) @binding(0) var<storage, read> q_in: array<f32>;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> scores: array<f32, 256>;
var<workgroup> red: array<f32, 2>;

@compute @workgroup_size(64)
fn attention_f32(@builtin(workgroup_id) wg_id: vec3<u32>,
                 @builtin(local_invocation_id) lid_: vec3<u32>) {
    let row = wg_id.x;
    if (row >= params.rows) { return; }
    let lid = lid_.x;
    let dim = params.dim;
    let qbase = row * dim;

    if (lid == 0u) {
        var maxv: f32 = -1.0e30;
        for (var kk: u32 = 0u; kk < params.kv; kk++) {
            var acc: f32 = 0.0;
            for (var j: u32 = 0u; j < dim; j++) {
                acc += q_in[qbase + j] * k_in[kk * dim + j];
            }
            let s = acc * params.scale;
            scores[kk] = s;
            maxv = max(maxv, s);
        }
        red[0] = maxv;
    }
    workgroupBarrier();

    if (lid == 0u) {
        var sum: f32 = 0.0;
        for (var kk: u32 = 0u; kk < params.kv; kk++) {
            sum += exp(scores[kk] - red[0]);
        }
        red[1] = sum;
    }
    workgroupBarrier();

    if (lid < dim) {
        var acc: f32 = 0.0;
        for (var kk: u32 = 0u; kk < params.kv; kk++) {
            acc += exp(scores[kk] - red[0]) * v_in[kk * dim + lid];
        }
        out[qbase + lid] = acc / red[1];
    }
}
"""

MATMUL_WGSL = r"""
struct Params {
    m: u32,
    n: u32,
    k: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> a_in: array<f32>;
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_out: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn matmul_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.m * params.n) { return; }
    let row = idx / params.n;
    let col = idx % params.n;
    var acc: f32 = 0.0;
    for (var kk: u32 = 0u; kk < params.k; kk++) {
        acc += a_in[row * params.k + kk] * b_in[kk * params.n + col];
    }
    c_out[idx] = acc;
}
"""


def _params_u32(*values: int) -> np.ndarray:
    arr = np.zeros(1, dtype=[(f"f{i}", "<u4") for i in range(4)])
    for i, value in enumerate(values):
        arr[f"f{i}"] = value
    return arr


def _attention_golden(q, k, v):
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = q.astype(np.float64) @ k.astype(np.float64).T * scale
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    return (weights @ v.astype(np.float64)).astype(np.float32)


# --------------------------------------------------------------------------
# 1. Engine facade parity across available backends
# --------------------------------------------------------------------------

def test_engine_backends_probe_honestly():
    engine = AtlasPureSiliconEngine()
    by_name = {i.name: i for i in engine.backends()}
    assert by_name["cpu"].available is True
    assert by_name["wgpu"].available is True
    # hip/metal report unavailable on this Windows host (no fabrication).
    for name in ("hip", "metal"):
        if not by_name[name].available:
            with pytest.raises(EngineError):
                AtlasPureSiliconEngine(backend=name)


def test_engine_ops_parity_across_backends():
    rng = np.random.default_rng(188)
    x = rng.standard_normal((4, 64)).astype(np.float32)
    w = rng.standard_normal((64,)).astype(np.float32)
    a = rng.standard_normal((16,)).astype(np.float32)
    b = rng.standard_normal((16,)).astype(np.float32)
    eps = 1e-6
    golden_norm = ((x.astype(np.float64)
                    / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps))
                   * w.astype(np.float64)).astype(np.float32)
    golden_add = (a.astype(np.float64) + b.astype(np.float64)).astype(np.float32)

    probe = AtlasPureSiliconEngine()
    available = [i.name for i in probe.backends() if i.available]
    assert "cpu" in available and "wgpu" in available
    def _to_numpy(value):
        if hasattr(value, "detach"):  # torch tensor (cuda/cpu engine paths)
            return value.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.asarray(value, dtype=np.float32)

    outputs = {}
    for name in available:
        engine = AtlasPureSiliconEngine(backend=name)
        got_norm = _to_numpy(engine.rmsnorm(x.copy(), w.copy(), eps))
        got_add = _to_numpy(engine.elementwise_add(a.copy(), b.copy()))
        assert got_norm.shape == golden_norm.shape
        assert float(np.max(np.abs(got_norm - golden_norm))) < 1e-4, name
        assert float(np.max(np.abs(got_add - golden_add))) < 1e-5, name
        outputs[name] = got_norm.reshape(-1)
        print(f"[6C GATE] backend={name} rmsnorm+add parity OK")

    names = list(outputs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            diff = float(np.max(np.abs(outputs[names[i]] - outputs[names[j]])))
            assert diff < 2e-4, f"{names[i]} vs {names[j]}: {diff}"


# --------------------------------------------------------------------------
# 2. WGSL attention contract kernel on live adapters
# --------------------------------------------------------------------------

def _run_attention(drv, q, k, v):
    rows, dim = q.shape
    kv = k.shape[0]
    if kv > 256 or dim > 64:
        raise ValueError("attention contract: kv<=256 and dim<=64 required")
    pipeline = drv.compile_compute(ATTENTION_WGSL, entry_point="attention_f32")
    bq = drv.create_storage_buffer(q, read_only=True)
    bk = drv.create_storage_buffer(k, read_only=True)
    bv = drv.create_storage_buffer(v, read_only=True)
    bout = drv.create_empty_storage_buffer(q.nbytes)
    params = np.zeros(1, dtype=[("rows", "<u4"), ("kv", "<u4"),
                                ("dim", "<u4"), ("scale", "<f4")])
    params["rows"], params["kv"], params["dim"] = rows, kv, dim
    params["scale"] = 1.0 / math.sqrt(dim)
    bparams = drv.create_uniform_buffer(params)
    drv.dispatch(pipeline, [bq, bk, bv, bout, bparams], (rows, 1, 1))
    return drv.read_buffer(bout, np.float32, (rows, dim))


_DRIVER_CACHE: dict[int, WgpuComputeDriver] = {}


def _drivers():
    adapters = WgpuComputeDriver.list_adapters()
    out = []
    seen = set()
    for info in adapters:
        key = (info.device, info.backend_type)
        if key in seen or info.backend_type.lower() not in ("vulkan", "d3d12"):
            continue
        seen.add(key)
        if info.index not in _DRIVER_CACHE:
            _DRIVER_CACHE[info.index] = WgpuComputeDriver(adapter_index=info.index)
        out.append(_DRIVER_CACHE[info.index])
    return out


_SWEEP_CHILD = r"""
import importlib.util, json, sys
sys.path.insert(0, sys.argv[2])
spec = importlib.util.spec_from_file_location("gate188", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
import numpy as np

legs = []
rng = np.random.default_rng(188)
q = rng.standard_normal((4, 32)).astype(np.float32)
k = rng.standard_normal((16, 32)).astype(np.float32)
v = rng.standard_normal((16, 32)).astype(np.float32)
golden = mod._attention_golden(q, k, v)
for drv in mod._drivers():
    label = f"{drv.info.device} [{drv.info.backend_type}]"
    got = mod._run_attention(drv, q, k, v)
    legs.append({"kind": "attention", "label": label,
                 "diff": float(np.max(np.abs(got - golden)))})
# kv=1 degenerate on the first driver (softmax identity => output == v)
drv0 = mod._drivers()[0]
rng2 = np.random.default_rng(3)
q1 = rng2.standard_normal((2, 16)).astype(np.float32)
k1 = rng2.standard_normal((1, 16)).astype(np.float32)
v1 = rng2.standard_normal((1, 16)).astype(np.float32)
got1 = mod._run_attention(drv0, q1, k1, v1)
legs.append({"kind": "attention-kv1", "label": f"{drv0.info.device} [{drv0.info.backend_type}]",
             "diff": float(np.max(np.abs(got1 - v1)))})
# matmul legs on the same drivers
rng3 = np.random.default_rng(11)
a = rng3.standard_normal((8, 48)).astype(np.float32)
b = rng3.standard_normal((48, 16)).astype(np.float32)
golden_mm = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
for drv in mod._drivers():
    pipeline = drv.compile_compute(mod.MATMUL_WGSL, entry_point="matmul_f32")
    ba = drv.create_storage_buffer(a, read_only=True)
    bb = drv.create_storage_buffer(b, read_only=True)
    bc = drv.create_empty_storage_buffer(golden_mm.nbytes)
    params = np.zeros(1, dtype=[("m", "<u4"), ("n", "<u4"), ("k", "<u4"), ("pad", "<u4")])
    params["m"], params["n"], params["k"] = 8, 16, 48
    bp = drv.create_uniform_buffer(params)
    drv.dispatch(pipeline, [ba, bb, bc, bp], ((8 * 16 + 63) // 64, 1, 1))
    got = drv.read_buffer(bc, np.float32, (8, 16))
    legs.append({"kind": "matmul", "label": f"{drv.info.device} [{drv.info.backend_type}]",
                 "diff": float(np.max(np.abs(got - golden_mm)))})
print("@@JSON@@" + json.dumps(legs))
"""


@pytest.fixture(scope="module")
def attention_legs():
    import subprocess
    proc = subprocess.run(
        [sys.executable, "-c", _SWEEP_CHILD, str(Path(__file__).resolve()), str(ROOT)],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    marker = "@@JSON@@"
    line = next(l for l in proc.stdout.splitlines() if l.startswith(marker))
    return json.loads(line[len(marker):])


def test_attention_matches_golden_on_live_adapters(attention_legs):
    attn = [leg for leg in attention_legs if leg["kind"] == "attention"]
    assert attn, "no attention legs ran"
    assert any("nvidia" in leg["label"].lower() and "vulkan" in leg["label"].lower()
               for leg in attn)
    for leg in attn:
        print(f"[6C GATE] attention {leg['label']} diff={leg['diff']:.2e}")
        assert leg["diff"] < 1e-4, leg


def test_attention_kv1_degenerate(attention_legs):
    kv1 = [leg for leg in attention_legs if leg["kind"] == "attention-kv1"]
    assert kv1 and kv1[0]["diff"] < 1e-5


def test_attention_shape_guards():
    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    q = np.zeros((2, 16), np.float32)
    v = np.zeros((1, 16), np.float32)
    with pytest.raises(ValueError, match="contract"):
        _run_attention(drv, q, np.zeros((300, 16), np.float32), v)


# --------------------------------------------------------------------------
# 3. WGSL matmul contract kernel
# --------------------------------------------------------------------------

def test_matmul_matches_golden_on_live_adapters(attention_legs):
    legs = [leg for leg in attention_legs if leg["kind"] == "matmul"]
    assert legs, "no matmul legs ran"
    assert any("nvidia" in leg["label"].lower() for leg in legs)
    for leg in legs:
        print(f"[6C GATE] matmul {leg['label']} diff={leg['diff']:.2e}")
        assert leg["diff"] < 1e-3, leg


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-188 PASS: Track 6C gate green (engine parity + attention + matmul)")
    raise SystemExit(rc)
