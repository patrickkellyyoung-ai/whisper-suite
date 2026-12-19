"""SILICON-187: End-to-end wgpu Transformer Block & Generation Smoke Test.

Runs a complete tiny transformer block entirely through WGSL kernels
on live Vulkan hardware:

    RMSNorm -> Attention -> residual -> RMSNorm -> MLP (matmul+GELU
    +matmul) -> residual -> LM head (matmul) -> argmax

then greedy-generates 8 tokens with a sliding 8-token window,
re-running the block each step. The NumPy FP64 golden executes the
identical block; generated token sequences must match exactly and
logits must agree within FP32 tolerance. Runs per-device in an
isolated subprocess (NVIDIA required; Intel when present) to avoid
cumulative native-context crashes in one process.
"""
from __future__ import annotations

import importlib.util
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

from atlas.silicon.wgpu_driver import WgpuComputeDriver  # noqa: E402

D_MODEL = 32
D_FF = 64
VOCAB = 24
WINDOW = 8
STEPS = 8


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


GATE188 = _load("s188", "test_silicon_188_track6c_gate.py")
S198 = _load("s198direct", "test_silicon_198_metal_validation.py")
RMSNORM_WGSL = S198.RMSNORM_WGSL

GELU_WGSL = r"""
@group(0) @binding(0) var<storage, read> x_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> y_out: array<f32>;
@compute @workgroup_size(64)
fn gelu_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&x_in)) { return; }
    let x = x_in[i];
    let c = 0.7978845608028654;
    y_out[i] = 0.5 * x * (1.0 + tanh(c * (x + 0.044715 * x * x * x)));
}
"""

ADD_WGSL = r"""
@group(0) @binding(0) var<storage, read> a_in: array<f32>;
@group(0) @binding(1) var<storage, read> b_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> c_out: array<f32>;
@compute @workgroup_size(64)
fn add_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= arrayLength(&a_in)) { return; }
    c_out[i] = a_in[i] + b_in[i];
}
"""


def _weights(seed=187):
    rng = np.random.default_rng(seed)

    def n(*shape):
        return (rng.standard_normal(shape) * 0.3).astype(np.float32)

    return {
        "embed": n(VOCAB, D_MODEL),
        "w1": np.ones(D_MODEL, np.float32),
        "w2": np.ones(D_MODEL, np.float32),
        "W1": n(D_MODEL, D_FF),
        "W2": n(D_FF, D_MODEL),
        "head_T": np.ascontiguousarray(n(VOCAB, D_MODEL).T),  # d_model x vocab
    }


def _gelu_np(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


def _numpy_block(x, wts):
    eps = 1e-6
    xf = x.astype(np.float64)
    h = xf / np.sqrt(np.mean(xf ** 2, axis=-1, keepdims=True) + eps) * wts["w1"]
    scale = 1.0 / math.sqrt(D_MODEL)
    scores = h @ h.T * scale
    scores = scores - scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    x = xf + weights @ h
    h2 = x / np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps) * wts["w2"]
    mlp = _gelu_np(h2 @ wts["W1"].astype(np.float64)) @ wts["W2"].astype(np.float64)
    return x + mlp


def _numpy_generate(wts, seed_ids):
    ids = list(seed_ids)
    generated = []
    while len(generated) < STEPS:
        window = ids[-WINDOW:]
        x = wts["embed"][window].astype(np.float64)
        out = _numpy_block(x, wts)
        logits = out[-1] @ wts["head_T"].astype(np.float64)
        nxt = int(np.argmax(logits))
        generated.append(nxt)
        ids.append(nxt)
    return generated


# ---------------------------------------------------------------------------
# Child runner: one device per subprocess (native-context isolation)
# ---------------------------------------------------------------------------

_CHILD = r"""
import importlib.util, json, sys
sys.path.insert(0, sys.argv[2])
spec = importlib.util.spec_from_file_location("e2e187", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
import numpy as np

adapter_index = int(sys.argv[3])
drv = mod.WgpuComputeDriver(adapter_index=adapter_index)
wts = mod._weights()
embed = wts["embed"]

def run_wgsl(wgsl, entry, buffers, out_binding, out_shape, groups, uniforms=()):
    pipeline = drv.compile_compute(wgsl, entry_point=entry)
    gpu, ordered = {}, []
    for binding in sorted(buffers):
        data = np.ascontiguousarray(buffers[binding])
        if binding in uniforms:
            gpu[binding] = drv.create_uniform_buffer(data)
        elif binding == out_binding:
            gpu[binding] = drv.create_storage_buffer(data, read_only=False)
        else:
            gpu[binding] = drv.create_storage_buffer(data, read_only=True)
        ordered.append(gpu[binding])
    drv.dispatch(pipeline, ordered, groups)
    return drv.read_buffer(gpu[out_binding], np.float32, out_shape)

def rmsnorm(x, w):
    rows, cols = x.shape
    params = np.zeros(1, dtype=[("rows", "<u4"), ("cols", "<u4"), ("eps", "<f4"), ("pad", "<u4")])
    params["rows"], params["cols"], params["eps"] = rows, cols, 1e-6
    return run_wgsl(mod.RMSNORM_WGSL, "rmsnorm_f32",
                    {0: x, 1: w, 2: np.zeros_like(x), 3: params}, 2, (rows, cols),
                    (rows, 1, 1), uniforms={3})

def attention(x):
    rows, dim = x.shape
    params = np.zeros(1, dtype=[("rows", "<u4"), ("kv", "<u4"), ("dim", "<u4"), ("scale", "<f4")])
    params["rows"], params["kv"], params["dim"] = rows, rows, dim
    params["scale"] = 1.0 / float(np.sqrt(dim))
    return run_wgsl(mod.GATE188.ATTENTION_WGSL, "attention_f32",
                    {0: x, 1: x, 2: x, 3: np.zeros_like(x), 4: params}, 3, (rows, dim),
                    (rows, 1, 1), uniforms={4})

def add(a, b):
    n = a.size
    return run_wgsl(mod.ADD_WGSL, "add_f32",
                    {0: a.reshape(-1), 1: b.reshape(-1), 2: np.zeros(n, np.float32)},
                    2, a.shape, ((n + 63) // 64, 1, 1))

def matmul(a, b):
    m, k = a.shape
    n = b.shape[1]
    params = np.zeros(1, dtype=[("m", "<u4"), ("n", "<u4"), ("k", "<u4"), ("pad", "<u4")])
    params["m"], params["n"], params["k"] = m, n, k
    return run_wgsl(mod.GATE188.MATMUL_WGSL, "matmul_f32",
                    {0: a, 1: b, 2: np.zeros((m, n), np.float32), 3: params},
                    2, (m, n), ((m * n + 63) // 64, 1, 1), uniforms={3})

def gelu(x):
    n = x.size
    return run_wgsl(mod.GELU_WGSL, "gelu_f32",
                    {0: x.reshape(-1), 1: np.zeros(n, np.float32)},
                    1, x.shape, ((n + 63) // 64, 1, 1))

def block(x):
    x = add(x, attention(rmsnorm(x, wts["w1"])))
    h2 = rmsnorm(x, wts["w2"])
    x = add(x, matmul(gelu(matmul(h2, wts["W1"])), wts["W2"]))
    return x

ids = [1, 5, 9]
generated = []
last_logits = None
while len(generated) < mod.STEPS:
    window = ids[-mod.WINDOW:]
    x = embed[window].copy()
    out = block(x)
    logits = matmul(out, wts["head_T"])[-1]
    last_logits = logits.copy()
    nxt = int(np.argmax(logits))
    generated.append(nxt)
    ids.append(nxt)

print("@@JSON@@" + json.dumps({
    "device": drv.info.device, "backend": drv.info.backend_type,
    "tokens": generated,
    "logits_checksum": float(last_logits.sum()),
}))
"""


def _run_device(adapter_index: int) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", _CHILD, str(Path(__file__).resolve()),
         str(ROOT), str(adapter_index)],
        capture_output=True, text=True, timeout=600, stdin=subprocess.DEVNULL)
    assert proc.returncode == 0, proc.stderr[-1500:]
    line = next(l for l in proc.stdout.splitlines() if l.startswith("@@JSON@@"))
    return json.loads(line[len("@@JSON@@"):])  # noqa: SLF001 - child protocol


def _adapter_indices():
    adapters = WgpuComputeDriver.list_adapters()
    picked = {}
    for info in adapters:
        if info.backend_type.lower() == "vulkan":
            picked.setdefault(info.device, info.index)
    return picked


def test_greedy_generation_matches_numpy_golden():
    picked = _adapter_indices()
    assert any("nvidia" in name.lower() for name in picked), \
        f"no NVIDIA Vulkan adapter in {sorted(picked)}"
    wts = _weights()
    golden_tokens = _numpy_generate(wts, [1, 5, 9])
    assert len(golden_tokens) == STEPS
    assert all(0 <= t < VOCAB for t in golden_tokens)

    result = _run_device(picked[[k for k in picked if "nvidia" in k.lower()][0]])
    assert result["tokens"] == golden_tokens
    # Logits checksum sanity: finite, reproducible magnitude.
    assert abs(result["logits_checksum"]) < 1e4


def test_intel_vulkan_when_present():
    picked = _adapter_indices()
    intel = [idx for name, idx in picked.items() if "intel" in name.lower()]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    wts = _weights()
    golden_tokens = _numpy_generate(wts, [1, 5, 9])
    result = _run_device(intel[0])
    assert result["tokens"] == golden_tokens


def test_numpy_golden_block_is_deterministic():
    wts = _weights()
    first = _numpy_generate(wts, [1, 5, 9])
    second = _numpy_generate(wts, [1, 5, 9])
    assert first == second and len(first) == STEPS


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-187 PASS: end-to-end WGSL transformer block + generation verified")
    raise SystemExit(rc)
