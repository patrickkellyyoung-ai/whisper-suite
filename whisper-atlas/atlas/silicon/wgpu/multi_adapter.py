"""Weighted host-staged compute shards across distinct live wgpu adapters."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import sys
import threading
from typing import Callable, Sequence, TypeVar

import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu_driver import WgpuComputeDriver

T = TypeVar("T")


@dataclass(frozen=True)
class Shard:
    adapter_index: int
    start: int
    stop: int


class MultiAdapterExecutor:
    """Parallel disjoint shards; no peer-memory or model-inference claim."""

    def __init__(
        self, indices: Sequence[int], *, backend: str = "auto",
        weights: Sequence[float] | None = None,
    ) -> None:
        ids = tuple(indices)
        if not ids or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids):
            raise ValueError("provide nonnegative integer adapter indices")
        if len(set(ids)) != len(ids):
            raise ValueError("adapter indices must be distinct")
        proportions = tuple(weights) if weights is not None else (1.0,) * len(ids)
        if len(proportions) != len(ids) or any(
            isinstance(w, bool) or not math.isfinite(w) or w <= 0 for w in proportions
        ) or not math.isfinite(sum(proportions)):
            raise ValueError("one finite positive weight is required per adapter")
        self.indices = ids
        self.weights = proportions
        self.drivers = tuple(open_adapter(backend, index=i) for i in ids)
        self._lock = threading.RLock()

    def shards(self, length: int) -> tuple[Shard, ...]:
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise ValueError("length must be a nonnegative integer")
        exact_weights = [Fraction(weight) for weight in self.weights]
        total = sum(exact_weights)
        ideals = [length * weight / total for weight in exact_weights]
        sizes = [math.floor(value) for value in ideals]
        remainder = length - sum(sizes)
        order = sorted(range(len(sizes)), key=lambda i: (-(ideals[i] - sizes[i]), i))
        for i in order[:remainder]:
            sizes[i] += 1
        start = 0
        result = []
        for index, size in zip(self.indices, sizes):
            result.append(Shard(index, start, start + size))
            start += size
        return tuple(result)

    def map_chunks(
        self, length: int, operation: Callable[[WgpuComputeDriver, Shard], T],
    ) -> tuple[T, ...]:
        """Run one callback per nonempty shard, returning input-order results."""
        shards = self.shards(length)
        work = [(driver, shard) for driver, shard in zip(self.drivers, shards)
                if shard.stop > shard.start]
        if not work:
            return ()
        with self._lock, ThreadPoolExecutor(max_workers=len(work), thread_name_prefix="silicon-split") as pool:
            futures = [pool.submit(operation, driver, shard) for driver, shard in work]
            return tuple(future.result() for future in futures)

    def vector_add(self, left: Sequence[float], right: Sequence[float]) -> np.ndarray:
        lhs = np.asarray(left, dtype=np.float32)
        rhs = np.asarray(right, dtype=np.float32)
        if lhs.ndim != 1 or rhs.ndim != 1 or lhs.shape != rhs.shape:
            raise ValueError("vector_add requires equal-length one-dimensional inputs")

        def compute(driver: WgpuComputeDriver, shard: Shard) -> np.ndarray:
            a = np.ascontiguousarray(lhs[shard.start:shard.stop])
            b = np.ascontiguousarray(rhs[shard.start:shard.stop])
            buffers = [driver.create_storage_buffer(a), driver.create_storage_buffer(b),
                       driver.create_empty_storage_buffer(a.nbytes)]
            try:
                pipeline = driver.compile_compute(_VECTOR_ADD_WGSL)
                driver.dispatch(pipeline, buffers, ((a.size + 63) // 64, 1, 1))
                return driver.read_buffer(buffers[2], np.float32, a.shape)
            finally:
                for buffer in buffers:
                    buffer.destroy()

        chunks = self.map_chunks(int(lhs.size), compute)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


def main() -> int:
    import pytest

    tests = Path(__file__).resolve().parents[3] / "tests" / "silicon" / "test_silicon_154_multi_adapter.py"
    result = pytest.main([str(tests), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_154_MULTI_ADAPTER_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
