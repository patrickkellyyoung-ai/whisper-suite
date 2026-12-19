"""Behavioral tests for the Top-K/Top-P/Min-P sampler."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from atlas.silicon.kernels.sampler_cu import prepare_probabilities, sample


def test_filters_obey_top_k_min_p_and_nucleus() -> None:
    logits = torch.tensor([0.0, 1.0, 2.0, 3.0])
    probs = prepare_probabilities(logits, top_k=3, min_p=0.2, top_p=0.8)
    assert probs.shape == logits.shape
    assert torch.isfinite(probs).all()
    assert torch.isclose(probs.sum(), torch.tensor(1.0))
    assert probs[0] == 0
    assert probs[3] > 0 and probs[2] > 0
    assert probs[1] == 0


def test_repetition_penalty_and_greedy_temperature() -> None:
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0])
    probs = prepare_probabilities(logits, temperature=0, repetition_penalty=4, history=[0])
    assert torch.equal(probs, torch.tensor([0.0, 1.0, 0.0, 0.0]))
    negative = prepare_probabilities(torch.tensor([-1.0, -2.0]), temperature=1,
                                     repetition_penalty=3, history=[0])
    assert negative[0] < negative[1]


def test_seeded_sampling_is_repeatable_and_top_k_constrained() -> None:
    logits = torch.tensor([0.0, 0.0, 0.0, 8.0])
    first = sample(logits, top_k=2, seed=991)
    second = sample(logits, top_k=2, seed=991)
    assert first == second == 3


@pytest.mark.parametrize("kwargs", [
    {"top_k": -1}, {"top_k": 9}, {"top_p": 0}, {"min_p": 1.1},
    {"temperature": -1}, {"repetition_penalty": 0}, {"history": [4]},
])
def test_invalid_parameters_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        prepare_probabilities(torch.ones(4), **kwargs)


def test_cuda_nvrtc_transform_when_device_is_available(monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device unavailable")
    from atlas.silicon import nvrtc_driver

    cache = Path(__file__).resolve().parents[2] / "target" / "silicon072_ptx"
    cache.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(nvrtc_driver, "PTX_CACHE_DIR", cache)
    logits = torch.tensor([4.0, 3.0, 2.0, 1.0], device="cuda")
    probs = prepare_probabilities(logits, temperature=0, repetition_penalty=4, history=[0])
    assert probs.device.type == "cuda"
    assert torch.equal(probs.cpu(), torch.tensor([0.0, 1.0, 0.0, 0.0]))
    assert sample(logits, top_k=1, seed=21) == 0


def main() -> int:
    test_filters_obey_top_k_min_p_and_nucleus()
    test_repetition_penalty_and_greedy_temperature()
    test_seeded_sampling_is_repeatable_and_top_k_constrained()
    print("SILICON-072 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
