"""Vectorized NumPy and torch CUDA temperature/top-K/min-P/top-P sampling."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


def _validate(size: int, temperature: float, top_k: int, top_p: float, min_p: float) -> None:
    if not size:
        raise ValueError("logits must be nonempty")
    if type(top_k) is not int or not 0 <= top_k <= size:
        raise ValueError("top_k must be zero or no greater than the vocabulary size")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")
    if not 0 < top_p <= 1 or not 0 <= min_p <= 1:
        raise ValueError("top_p must be in (0, 1] and min_p must be in [0, 1]")


def numpy_probabilities(logits: np.ndarray, *, temperature: float = 1.0,
                        top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> np.ndarray:
    """Return original-order probabilities; ties favor lower token IDs."""
    data = np.asarray(logits, dtype=np.float64)
    if data.ndim != 1:
        raise ValueError("logits must be one-dimensional")
    _validate(data.size, temperature, top_k, top_p, min_p)
    if not np.all(np.isfinite(data) | np.isneginf(data)) or np.all(np.isneginf(data)):
        raise ValueError("logits must be finite or masked, with at least one finite token")
    output = np.zeros_like(data)
    if temperature == 0:
        output[np.argmax(data)] = 1
        return output
    order = np.argsort(-data, kind="stable") if top_k or top_p < 1 else None
    if order is not None and top_k:
        order = order[:top_k]
    scores = data if order is None else data[order]
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp((scores - scores.max()) / temperature)
    if min_p:
        weights[weights < min_p] = 0
    probs = weights / weights.sum()
    if top_p < 1:
        probs[np.cumsum(probs) - probs >= top_p] = 0
        probs /= probs.sum()
    if order is None:
        return probs
    output[order] = probs
    return output


def tensor_probabilities(logits: torch.Tensor, *, temperature: float = 1.0,
                         top_k: int = 0, top_p: float = 1.0, min_p: float = 0.0) -> torch.Tensor:
    """Keep filtering and probabilities on the input tensor's device."""
    import torch

    if logits.ndim != 1 or not logits.is_floating_point():
        raise ValueError("logits must be a one-dimensional floating-point tensor")
    _validate(logits.numel(), temperature, top_k, top_p, min_p)
    finite = logits.isfinite()
    if not bool((finite | logits.isneginf()).all() & finite.any()):
        raise ValueError("logits must be finite or masked, with at least one finite token")
    data = logits if logits.dtype == torch.float64 else logits.float()
    if temperature == 0:
        return torch.zeros_like(data).scatter(0, data.argmax().reshape(1), 1.0)
    order = torch.argsort(data, descending=True, stable=True) if top_k or top_p < 1 else None
    if order is not None and top_k:
        order = order[:top_k]
    scores = data if order is None else data[order]
    centered = scores - scores.max()
    # Avoid a subnormal temperature rounding to zero in low precision.
    if temperature < torch.finfo(centered.dtype).tiny:
        centered = scores.double() - scores.max().double()
    weights = (centered / temperature).exp()
    if min_p:
        weights = weights.masked_fill(weights < min_p, 0)
    probs = weights / weights.sum()
    if top_p < 1:
        probs = probs.masked_fill(probs.cumsum(0) - probs >= top_p, 0)
        probs = probs / probs.sum()
    return probs if order is None else torch.zeros_like(data, dtype=probs.dtype).scatter(0, order, probs)


def sample(logits: np.ndarray | torch.Tensor, *, temperature: float = 1.0, top_k: int = 0,
           top_p: float = 1.0, min_p: float = 0.0, seed: int | None = None) -> int:
    """Return a token ID, using an isolated backend RNG when seeded."""
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**64):
        raise ValueError("seed must be an unsigned 64-bit integer")
    filters = dict(temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p)
    if isinstance(logits, np.ndarray):
        probs = numpy_probabilities(logits, **filters)
        if temperature == 0:
            return int(probs.argmax())
        return int(np.random.default_rng(seed).choice(probs.size, p=probs))

    import torch

    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a NumPy array or torch tensor")
    probs = tensor_probabilities(logits, **filters)
    if temperature == 0:
        return int(probs.argmax().item())
    generator = torch.Generator(device=probs.device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return int(torch.multinomial(probs, 1, generator=generator).item())


def main() -> int:
    import unittest

    tests = Path(__file__).resolve().parents[3] / "tests"
    suite = unittest.defaultTestLoader.discover(str(tests), pattern="test_native_sampler_core.py")
    if suite.countTestCases() == 0 or not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        return 1
    print("ATLAS3_095_OK: native vectorized sampling and device parity verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
