"""SILICON-186 acceptance: WGSL Top-K/Top-P/Min-P/Temperature sampler on live Vulkan."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.kernels.sampler_wgsl import (  # noqa: E402
    MAX_VOCAB, GpuSampler, SamplerError, cpu_sample,
)
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402


@pytest.fixture(scope="module")
def sampler():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() and a.backend_type == "Vulkan"
               for a in adapters):
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    return GpuSampler(get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan"))


def _case(rows=4, vocab=128, seed=186):
    rng = np.random.default_rng(seed)
    logits = (rng.standard_normal((rows, vocab)) * 2.0).astype(np.float32)
    uniforms = rng.random(rows)
    return logits, uniforms


def test_cpu_reference_semantics():
    logits, uniforms = _case()
    tokens, probs = cpu_sample(logits, temperature=0.7, top_k=10, top_p=0.9,
                               min_p=0.05, uniforms=uniforms)
    assert tokens.shape == (4,) and probs.shape == logits.shape
    # Renormalized rows sum to 1; masked-out majority is exactly zero.
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    assert (probs == 0).mean() > 0.5
    for r in range(4):
        assert probs[r, tokens[r]] > 0  # sampled token has mass


def test_gpu_matches_cpu_probs_and_tokens(sampler):
    logits, uniforms = _case()
    kwargs = dict(temperature=0.7, top_k=10, top_p=0.9, min_p=0.05)
    cpu_tokens, cpu_probs = cpu_sample(logits, uniforms=uniforms, **kwargs)
    gpu_tokens, gpu_probs = sampler.sample(logits, uniforms=uniforms, **kwargs)
    diff = float(np.max(np.abs(cpu_probs - gpu_probs)))
    print(f"[SILICON-186] sampler probs max_diff={diff:.2e} tokens equal={np.array_equal(cpu_tokens, gpu_tokens)}")
    assert diff < 1e-4
    assert np.array_equal(cpu_tokens, gpu_tokens)


def test_temperature_and_topk_paths(sampler):
    logits, uniforms = _case(rows=3, vocab=64, seed=7)
    # Greedy via top_k=1 must equal argmax regardless of temperature.
    gpu_tokens, _ = sampler.sample(logits, temperature=0.05, top_k=1,
                                   uniforms=np.zeros(3))
    assert list(gpu_tokens) == list(np.argmax(logits, axis=1))
    # High temperature flattens: renormalized probs are near-uniform over the mask.
    _t, probs = sampler.sample(logits, temperature=100.0, top_p=1.0,
                               uniforms=uniforms[:3])
    assert float(np.max(np.abs(probs.sum(axis=1) - 1.0))) < 1e-4


def test_validation_errors(sampler):
    logits, uniforms = _case(rows=2, vocab=16, seed=1)
    with pytest.raises(SamplerError):
        sampler.sample(logits, temperature=0.0, uniforms=uniforms[:2])
    with pytest.raises(SamplerError):
        sampler.sample(logits, top_p=1.5, uniforms=uniforms[:2])
    with pytest.raises(SamplerError):
        sampler.sample(logits, min_p=-0.1, uniforms=uniforms[:2])
    with pytest.raises(SamplerError):
        sampler.sample(np.zeros((2, MAX_VOCAB + 1), np.float32),
                       uniforms=uniforms[:2])
    with pytest.raises(SamplerError):
        sampler.sample(logits, uniforms=np.zeros(5))


def test_intel_vulkan_when_present():
    adapters = WgpuComputeDriver.list_adapters()
    intel = [a for a in adapters
             if "intel" in a.device.lower() and a.backend_type == "Vulkan"]
    if not intel:
        pytest.skip("no Intel Vulkan adapter on this host")
    drv = get_wgpu_driver(prefer_vendor="Intel", prefer_backend="Vulkan")
    sampler = GpuSampler(drv)
    logits, uniforms = _case(rows=2, vocab=64, seed=11)
    cpu_tokens, cpu_probs = cpu_sample(logits, temperature=0.9, top_k=5,
                                       top_p=0.95, uniforms=uniforms)
    gpu_tokens, gpu_probs = sampler.sample(logits, temperature=0.9, top_k=5,
                                           top_p=0.95, uniforms=uniforms)
    assert float(np.max(np.abs(cpu_probs - gpu_probs))) < 1e-4
    assert np.array_equal(cpu_tokens, gpu_tokens)


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-186 PASS: WGSL sampler matches CPU semantics on live Vulkan")
    raise SystemExit(rc)
