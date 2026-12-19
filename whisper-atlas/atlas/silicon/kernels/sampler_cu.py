"""Top-K / top-P / min-P sampling with NVRTC logits transform on CUDA.

Filtering and categorical sampling use PyTorch's well-defined tensor ops;
the CUDA path runs an ATLAS-owned NVRTC kernel for temperature and repetition
penalty before filtering. CPU tensors use the same policy and provide an
offline reference path.
"""
from __future__ import annotations

import ctypes
from typing import Iterable

import torch

from atlas.silicon.nvrtc_driver import get_driver

SAMPLER_CU = r"""
extern "C" __global__ void transform_sampling_logits(
    const float* __restrict__ logits,
    const unsigned char* __restrict__ seen,
    float* __restrict__ output,
    float temperature,
    float repetition_penalty,
    int vocab_size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vocab_size) return;
    float value = logits[i];
    if (seen[i]) value = value < 0.0f ? value * repetition_penalty : value / repetition_penalty;
    output[i] = temperature > 0.0f ? value / temperature : value;
}
"""


def _validate(logits: torch.Tensor, top_k: int, top_p: float, min_p: float,
              temperature: float, repetition_penalty: float,
              history: Iterable[int]) -> list[int]:
    if not isinstance(logits, torch.Tensor) or logits.ndim != 1 or logits.numel() == 0:
        raise ValueError("logits must be a nonempty one-dimensional tensor")
    if not logits.is_floating_point():
        raise TypeError("logits must use a floating-point dtype")
    if not torch.isfinite(logits).all().item():
        raise ValueError("logits must be finite")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 0 <= top_k <= logits.numel():
        raise ValueError("top_k must be zero (disabled) or in [1, vocabulary size]")
    for name, value, low, high, include_low in (
        ("top_p", top_p, 0.0, 1.0, False),
        ("min_p", min_p, 0.0, 1.0, True),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
            raise ValueError(f"{name} must be in [0, 1]")
        if name == "top_p" and value == 0:
            raise ValueError("top_p must be greater than zero")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0:
        raise ValueError("temperature must be a nonnegative number")
    if isinstance(repetition_penalty, bool) or not isinstance(repetition_penalty, (int, float)) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be positive")
    values = list(history)
    if any(isinstance(token, bool) or not isinstance(token, int) or not 0 <= token < logits.numel()
           for token in values):
        raise ValueError("history token IDs must be integers within the vocabulary")
    return values


def _transform_cpu(logits: torch.Tensor, history: list[int], temperature: float,
                   repetition_penalty: float) -> torch.Tensor:
    scores = logits.to(dtype=torch.float32).clone()
    if history:
        seen = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
        seen[history] = True
        selected = scores[seen]
        scores[seen] = torch.where(selected < 0, selected * repetition_penalty,
                                   selected / repetition_penalty)
    if temperature > 0:
        scores.div_(temperature)
    return scores


def _transform_cuda(logits: torch.Tensor, history: list[int], temperature: float,
                    repetition_penalty: float) -> torch.Tensor:
    device_index = logits.device.index if logits.device.index is not None else torch.cuda.current_device()
    source = logits.contiguous().to(dtype=torch.float32)
    seen = torch.zeros(source.numel(), dtype=torch.uint8, device=source.device)
    if history:
        seen[history] = 1
    output = torch.empty_like(source)
    driver = get_driver()
    kernel = driver.get_function(SAMPLER_CU, "transform_sampling_logits", device_idx=device_index)
    threads = 256
    blocks = (source.numel() + threads - 1) // threads
    stream = torch.cuda.current_stream(device_index)
    driver.launch(kernel, (blocks, 1, 1), (threads, 1, 1),
                  [source, seen, output, ctypes.c_float(float(temperature)),
                   ctypes.c_float(float(repetition_penalty)), ctypes.c_int32(source.numel())],
                  stream_ptr=stream.cuda_stream)
    source.record_stream(stream)
    seen.record_stream(stream)
    output.record_stream(stream)
    return output


def prepare_probabilities(logits: torch.Tensor, *, top_k: int = 0, top_p: float = 1.0,
                          min_p: float = 0.0, temperature: float = 1.0,
                          repetition_penalty: float = 1.0,
                          history: Iterable[int] = ()) -> torch.Tensor:
    """Return normalized probabilities after repetition, temperature, and filters.

    Filter order: temperature/repetition, exact top-K, min-P relative to the
    largest softmax probability, then nucleus top-P. A top-P value keeps at
    least the highest-scoring token. At temperature zero this returns a greedy
    one-hot distribution after repetition penalty.
    """
    seen_ids = _validate(logits, top_k, top_p, min_p, temperature, repetition_penalty, history)
    if logits.is_cuda:
        scores = _transform_cuda(logits, seen_ids, temperature, repetition_penalty)
    else:
        scores = _transform_cpu(logits, seen_ids, temperature, repetition_penalty)
    if temperature == 0:
        probs = torch.zeros_like(scores)
        probs[torch.argmax(scores)] = 1.0
        return probs

    if top_k:
        keep = torch.topk(scores, top_k, sorted=False).indices
        filtered = torch.full_like(scores, float("-inf"))
        filtered[keep] = scores[keep]
        scores = filtered
    probs = torch.softmax(scores, dim=-1)
    if min_p > 0:
        probs = torch.where(probs >= probs.max() * float(min_p), probs, 0.0)
    probs = probs / probs.sum()
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        remove = torch.cumsum(sorted_probs, dim=-1) - sorted_probs >= float(top_p)
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        probs = torch.zeros_like(probs).scatter(0, sorted_indices, sorted_probs)
        probs = probs / probs.sum()
    return probs


def sample(logits: torch.Tensor, *, top_k: int = 0, top_p: float = 1.0,
           min_p: float = 0.0, temperature: float = 1.0,
           repetition_penalty: float = 1.0, history: Iterable[int] = (),
           seed: int | None = None) -> int:
    """Sample one token ID. Seeded calls use a device-local torch generator."""
    probs = prepare_probabilities(logits, top_k=top_k, top_p=top_p, min_p=min_p,
                                  temperature=temperature,
                                  repetition_penalty=repetition_penalty, history=history)
    if seed is None or temperature == 0:
        return int(torch.multinomial(probs, 1).item()) if temperature > 0 else int(torch.argmax(probs).item())
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer or None")
    generator = torch.Generator(device=probs.device)
    generator.manual_seed(seed)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def main() -> int:
    logits = torch.tensor([0.0, 1.0, 4.0])
    if sample(logits, temperature=0.0, history=[2], repetition_penalty=10.0) != 1:
        raise RuntimeError("sampler smoke failed repetition penalty / greedy selection")
    print("SILICON-072 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
