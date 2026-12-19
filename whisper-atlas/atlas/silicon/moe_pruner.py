"""Measured GPU MoE dispatch activity and explicit, reversible pruning plans."""
from __future__ import annotations

import ctypes
import math
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from atlas.silicon.nvrtc_driver import get_driver


ACTIVITY_CU = r"""
extern "C" __global__ void atlas_expert_activity(
    const long long* ids, const float* weights, unsigned long long* visits,
    double* mass, unsigned long long n) {
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += (unsigned long long)gridDim.x * blockDim.x) {
        int expert = (int)ids[i];
        atomicAdd(visits + expert, 1ULL);
        atomicAdd(mass + expert, (double)weights[i]);
    }
}
"""


@dataclass(frozen=True)
class ActivitySnapshot:
    counts: tuple[int, ...]
    weight_sums: tuple[float, ...]
    observed_tokens: int


@dataclass(frozen=True)
class PruningPlan:
    kept: tuple[int, ...]
    removed: tuple[int, ...]

    def __post_init__(self):
        if type(self.kept) is not tuple or type(self.removed) is not tuple:
            raise ValueError("plan IDs must be immutable tuples")
        ids = self.kept + self.removed
        if (not self.kept or any(type(value) is not int for value in ids)
                or sorted(ids) != list(range(len(ids)))):
            raise ValueError("plan must partition all original expert IDs and retain at least one")

    @property
    def old_to_new(self) -> tuple[int, ...]:
        mapping = [-1] * (len(self.kept) + len(self.removed))
        for new, old in enumerate(self.kept):
            mapping[old] = new
        return tuple(mapping)


def prune_expert_tensor(tensor: torch.Tensor, plan: PruningPlan) -> torch.Tensor:
    """Physically select retained expert rows into independent storage.

    Apply the same plan to every expert parameter and router row. The explicit
    old_to_new mapping must be used for external IDs; no model graph is rewritten
    implicitly, and pruning is not proof of quality preservation on unseen data.
    """
    if not isinstance(tensor, torch.Tensor) or tensor.ndim < 1:
        raise ValueError("expert tensor must have a leading expert dimension")
    if not isinstance(plan, PruningPlan) or tensor.shape[0] != len(plan.kept) + len(plan.removed):
        raise ValueError("expert tensor does not match the pruning plan")
    if tensor.requires_grad:
        raise ValueError("pruning is inference-only; detach the expert tensor explicitly")
    indices = torch.tensor(plan.kept, device=tensor.device, dtype=torch.int64)
    return tensor.index_select(0, indices)


class ExpertActivityProfiler:
    """Count dispatch slots and routing mass with native 64-bit CUDA atomics.

    Counts are assignments, not unique-token counts: duplicate IDs in a row
    count repeatedly. record() validates ranges and finite nonnegative weights
    with a host sync. Event-chained mutations work across caller streams.
    Snapshots synchronously copy owned counter clones, not live mutable state.
    """

    def __init__(self, experts: int, *, device: int = 0):
        if isinstance(experts, bool) or not isinstance(experts, int) or not 1 <= experts <= 2**31 - 1:
            raise ValueError("experts must be in 1..INT_MAX")
        if isinstance(device, bool) or not isinstance(device, int) or not 0 <= device < torch.cuda.device_count():
            raise ValueError("device must name a live CUDA device")
        self.experts = experts
        self.device = torch.device("cuda", device)
        self._lock = threading.RLock()
        self._tokens = self._assignments = 0
        with torch.cuda.device(self.device):
            self._counts = torch.zeros(experts, device=self.device, dtype=torch.int64)
            self._mass = torch.zeros(experts, device=self.device, dtype=torch.float64)
            self._tail = torch.cuda.Event()
            self._tail.record(torch.cuda.current_stream(self.device))

    def record(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        if (not isinstance(ids, torch.Tensor) or not isinstance(weights, torch.Tensor)
                or ids.device != self.device or weights.device != self.device
                or ids.dtype != torch.int64 or weights.dtype != torch.float32):
            raise ValueError("IDs/weights must be CUDA int64/float32 on the profiler device")
        if (ids.ndim < 1 or ids.shape != weights.shape or ids.shape[-1] < 1
                or not ids.is_contiguous() or not weights.is_contiguous() or weights.requires_grad):
            raise ValueError("IDs/weights must have identical contiguous [..., K>0] inference shapes")
        count = ids.numel()
        if count == 0:
            return
        if not ((ids >= 0) & (ids < self.experts)).all().item():
            raise ValueError("dispatch expert ID is outside the configured expert bank")
        if not (torch.isfinite(weights) & (weights >= 0)).all().item():
            raise ValueError("routing weights must be finite and nonnegative")
        with self._lock, torch.cuda.device(self.device):
            if self._assignments + count > 2**63 - 1:
                raise OverflowError("expert assignment counters would overflow int64")
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._tail)
            driver = get_driver()
            function = driver.get_function(ACTIVITY_CU, "atlas_expert_activity", device_idx=self.device.index)
            driver.launch(function, (min((count + 255) // 256, 65535), 1, 1), (256, 1, 1),
                          [ids, weights, self._counts, self._mass, ctypes.c_uint64(count)],
                          stream_ptr=stream.cuda_stream)
            for value in (ids, weights, self._counts, self._mass):
                value.record_stream(stream)
            self._tail = stream.record_event()
            self._tokens += count // ids.shape[-1]
            self._assignments += count

    def snapshot(self) -> ActivitySnapshot:
        with self._lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._tail)
            counts, mass = self._counts.clone(), self._mass.clone()
            self._tail = stream.record_event()
            tokens = self._tokens
        return ActivitySnapshot(tuple(counts.cpu().tolist()), tuple(mass.cpu().tolist()), tokens)

    def reset(self) -> None:
        with self._lock, torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(self._tail)
            self._counts.zero_()
            self._mass.zero_()
            self._counts.record_stream(stream)
            self._mass.record_stream(stream)
            self._tail = stream.record_event()
            self._tokens = self._assignments = 0

    def plan(self, *, min_count: int = 1, min_fraction: float = 0.,
             min_tokens: int = 1, protected: tuple[int, ...] = ()) -> PruningPlan:
        """Plan from observed assignment frequency, retaining protected experts."""
        for name, value, minimum in (("min_count", min_count, 0), ("min_tokens", min_tokens, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if (isinstance(min_fraction, bool) or not isinstance(min_fraction, (int, float))
                or not math.isfinite(min_fraction) or not 0 <= min_fraction <= 1):
            raise ValueError("min_fraction must be finite and in 0..1")
        protected = tuple(protected)
        if any(type(expert) is not int or not 0 <= expert < self.experts for expert in protected):
            raise ValueError("protected expert IDs must be in range")
        snapshot = self.snapshot()
        if snapshot.observed_tokens < min_tokens:
            raise ValueError("insufficient observed tokens for a pruning decision")
        total = sum(snapshot.counts)
        kept = tuple(expert for expert, count in enumerate(snapshot.counts)
                     if expert in protected or (count >= min_count and count / total >= min_fraction))
        removed = tuple(expert for expert in range(self.experts) if expert not in kept)
        return PruningPlan(kept, removed)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_075_moe_pruner.py"
    result = pytest.main([str(tests), "-q", "-s"])
    if result == 0:
        print("SILICON_075_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
