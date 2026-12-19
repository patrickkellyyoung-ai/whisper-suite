"""MoE shared-expert parallel branch executor (Qwen-MoE / DeepSeek-MoE style).

Qwen2-MoE and DeepSeek-MoE layers have two branches over the same input:

  * a shared expert: a dense SwiGLU feed-forward applied to every token, optionally scaled
    by a learned sigmoid gate (Qwen2-MoE: y_shared = sigmoid(x . g) * FFN(x));
  * the routed experts: the top-K sparse MoE output for each token.

The layer output is y = y_shared + y_routed. The two branches read the same x and do not
depend on each other, so the executor runs them concurrently on a thread pool and then
sums the results. SwiGLU FFN:

    FFN(x) = (silu(x @ W_gate) * (x @ W_up)) @ W_down,   silu(z) = z * sigmoid(z)

This executor runs on the CPU with NumPy. It is the branch-scheduling layer; the GPU
matmul kernels for the individual projections are separate work.

Deliverable: whisper_atlas/atlas/native/runtime/moe_shared_expert.py
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


def silu(z: np.ndarray) -> np.ndarray:
    return z / (1.0 + np.exp(-z))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass(frozen=True)
class SharedExpert:
    w_gate: np.ndarray  # [D, F]
    w_up: np.ndarray    # [D, F]
    w_down: np.ndarray  # [F, D]
    gate: Optional[np.ndarray] = None  # [D] sigmoid gate vector, or None for ungated

    def __post_init__(self):
        d, f = self.w_gate.shape
        if self.w_up.shape != (d, f):
            raise ValueError("w_up must match w_gate")
        if self.w_down.shape != (f, d):
            raise ValueError("w_down must be [F, D]")
        if self.gate is not None and self.gate.shape != (d,):
            raise ValueError("gate must be [D]")

    @property
    def model_dim(self) -> int:
        return self.w_gate.shape[0]

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.model_dim:
            raise ValueError(f"x must be [tokens, {self.model_dim}]")
        hidden = silu(x @ self.w_gate) * (x @ self.w_up)
        y = hidden @ self.w_down
        if self.gate is not None:
            y = sigmoid(x @ self.gate)[:, None] * y
        return y.astype(np.float32)


def sequential_forward(
    x: np.ndarray, shared: SharedExpert, routed: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Reference: run the branches one after the other."""
    return shared.forward(x) + np.asarray(routed(x), dtype=np.float32)


class MoeParallelExecutor:
    """Runs the shared-expert and routed-expert branches concurrently over the same input."""

    def __init__(self, max_workers: int = 2):
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def forward(self, x: np.ndarray, shared: SharedExpert, routed: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        x = np.ascontiguousarray(x, dtype=np.float32)
        f_shared = self._pool.submit(shared.forward, x)
        f_routed = self._pool.submit(routed, x)
        routed_out = np.asarray(f_routed.result(), dtype=np.float32)
        shared_out = f_shared.result()
        if routed_out.shape != shared_out.shape:
            raise ValueError("branch outputs must share a shape")
        return shared_out + routed_out

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "MoeParallelExecutor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def main() -> int:
    """Self-check: a gated shared expert plus a routed branch, parallel vs sequential."""
    rng = np.random.default_rng(0)
    d, f, t = 32, 64, 10
    shared = SharedExpert(
        w_gate=rng.standard_normal((d, f)).astype(np.float32) * 0.1,
        w_up=rng.standard_normal((d, f)).astype(np.float32) * 0.1,
        w_down=rng.standard_normal((f, d)).astype(np.float32) * 0.1,
        gate=rng.standard_normal(d).astype(np.float32) * 0.1,
    )
    x = rng.standard_normal((t, d)).astype(np.float32)
    routed = lambda z: 0.5 * z  # stand-in routed branch with a known output
    with MoeParallelExecutor() as ex:
        par = ex.forward(x, shared, routed)
    seq = sequential_forward(x, shared, routed)
    assert par.shape == (t, d)
    assert np.allclose(par, seq, atol=1e-5)
    print("MOE_SHARED_EXPERT_SELFTEST: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
