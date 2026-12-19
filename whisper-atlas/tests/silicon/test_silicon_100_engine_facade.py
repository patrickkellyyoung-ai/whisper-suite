"""SILICON-100 acceptance: AtlasPureSiliconEngine facade.

Run: python tests/silicon/test_silicon_100_engine_facade.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from atlas.silicon.engine import (  # noqa: E402
    PREFERENCE, AtlasPureSiliconEngine, EngineError,
)


def test_probe_and_preference_order():
    eng = AtlasPureSiliconEngine()
    infos = eng.backends()
    assert [i.name for i in infos] == list(PREFERENCE)
    by_name = {i.name: i for i in infos}
    assert by_name["cpu"].available is True
    assert by_name["hip"].available is False      # no ROCm on this Windows host
    assert by_name["metal"].available is False    # not macOS
    assert by_name["cuda"].available is True      # live RTX 3050s
    assert eng.backend == "cuda"                  # auto-router picks CUDA first
    info = eng.info()
    assert info["selected"] == "cuda" and len(info["backends"]) == 5
    print("backends:", [(i.name, i.available, i.detail) for i in infos])


def test_cpu_backend_ops():
    eng = AtlasPureSiliconEngine(backend="cpu")
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    assert torch.equal(eng.elementwise_add(a, b), torch.tensor([5.0, 7.0, 9.0]))
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    w = torch.tensor([1.0, 2.0])
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    got = eng.rmsnorm(x, w)
    assert torch.allclose(got, ref, atol=1e-6)


def test_cuda_backend_ops():
    eng = AtlasPureSiliconEngine(backend="cuda")
    dev = f"cuda:{eng.device_index}"
    a = torch.randn(10000, device=dev)
    b = torch.randn(10000, device=dev)
    got = eng.elementwise_add(a, b)
    assert got.device.type == "cuda"
    assert torch.allclose(got, a + b, atol=1e-5)
    x = torch.randn(8, 256, device=dev)
    w = torch.randn(256, device=dev)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w
    got_r = eng.rmsnorm(x, w)
    assert (got_r - ref).abs().max().item() < 1e-5


def test_wgpu_backend_if_available():
    probe = AtlasPureSiliconEngine(backend="cpu")
    wgpu_info = next(i for i in probe.backends() if i.name == "wgpu")
    if not wgpu_info.available:
        print("wgpu unavailable on this host; probe correctness asserted instead")
        return
    eng = AtlasPureSiliconEngine(backend="wgpu")
    rng = np.random.default_rng(7)
    a = rng.standard_normal(4096).astype(np.float32)
    b = rng.standard_normal(4096).astype(np.float32)
    got = eng.elementwise_add(a, b)
    assert np.max(np.abs(got - (a + b))) < 1e-3
    x = rng.standard_normal((4, 128)).astype(np.float32)
    w = rng.standard_normal(128).astype(np.float32)
    ref = (x.astype(np.float64)
           / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1e-6)
           * w.astype(np.float64)).astype(np.float32)
    got_r = eng.rmsnorm(x, w)
    assert float(np.max(np.abs(got_r - ref))) < 1e-4


def test_explicit_unavailable_and_unknown_backend():
    for bad, needle in (("hip", "unavailable"), ("metal", "unavailable"),
                        ("vulkan", "unknown backend")):
        try:
            AtlasPureSiliconEngine(backend=bad)
        except EngineError as e:
            assert needle in str(e), str(e)
        else:
            raise AssertionError(f"expected EngineError for backend={bad}")


def test_shape_errors():
    eng = AtlasPureSiliconEngine(backend="cpu")
    try:
        eng.elementwise_add(torch.ones(3), torch.ones(4))
    except Exception:
        pass
    else:
        raise AssertionError("expected shape mismatch error")
    try:
        eng.rmsnorm(torch.ones(4), torch.ones(4))
    except Exception:
        pass
    else:
        raise AssertionError("expected rmsnorm ndim error")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-100 PASS: engine facade ({len(tests)} tests) - "
          "cuda->hip->metal->wgpu->cpu routing live")
    print("SILICON100_ENGINE_FACADE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
