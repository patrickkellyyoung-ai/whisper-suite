"""SILICON-154: real heterogeneous GPU shards and deterministic reconstruction."""
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.adapters import select_adapter
from atlas.silicon.wgpu.multi_adapter import MultiAdapterExecutor


@pytest.fixture
def executor():
    nvidia = select_adapter("vulkan", vendor="NVIDIA")
    intel = select_adapter("vulkan", vendor="Intel")
    return MultiAdapterExecutor([nvidia.index, intel.index], backend="vulkan", weights=[3, 1])


@pytest.mark.parametrize("length", [0, 1, 2, 63, 64, 65, 129, 4099])
def test_real_split_vector_add(executor, length):
    lhs = np.linspace(-2, 8, length, dtype=np.float32)
    rhs = np.linspace(3, -5, length, dtype=np.float32)
    np.testing.assert_array_equal(executor.vector_add(lhs, rhs), lhs + rhs)
    shards = executor.shards(length)
    assert shards[0].start == 0
    assert shards[-1].stop == length
    assert shards[0].stop == shards[1].start
    assert shards == executor.shards(length)
    if length == 4099:
        assert shards[0].stop == 3074
        print("live heterogeneous split:", [(d.info.device, s) for d, s in zip(executor.drivers, shards)])


def test_callbacks_are_parallel_ordered_and_errors_join_workers(executor):
    barrier = threading.Barrier(2)
    names = []

    def operation(driver, shard):
        names.append(threading.current_thread().name)
        barrier.wait(timeout=10)
        return driver.info.index, shard.start, shard.stop

    result = executor.map_chunks(100, operation)
    assert result == ((executor.indices[0], 0, 75), (executor.indices[1], 75, 100))
    assert len(set(names)) == 2

    def fail(driver, shard):
        raise RuntimeError(f"compute failed on adapter {shard.adapter_index}")

    with pytest.raises(RuntimeError, match="compute failed"):
        executor.map_chunks(100, fail)
    assert not any(t.name.startswith("silicon-split") for t in threading.enumerate())
    np.testing.assert_array_equal(executor.vector_add([2, 3], [7, 8]), [9, 11])


@pytest.mark.parametrize("indices,weights", [
    ([], None), ([0, 0], None), ([-1], None), ([True], None),
    ([0, 2], [0, 1]), ([0, 2], [float("nan"), 1]),
    ([0, 2], [float("inf"), 1]), ([0, 2], [1]),
])
def test_invalid_configuration(indices, weights):
    with pytest.raises(ValueError):
        MultiAdapterExecutor(indices, weights=weights)


def test_invalid_inputs_and_empty_map(executor):
    with pytest.raises(ValueError, match="equal-length"):
        executor.vector_add([1], [1, 2])
    with pytest.raises(ValueError, match="one-dimensional"):
        executor.vector_add([[1]], [[2]])
    with pytest.raises(ValueError, match="nonnegative"):
        executor.shards(-1)
    assert executor.map_chunks(0, lambda driver, shard: pytest.fail("empty shards must not execute")) == ()
    huge = 2**64 + 1
    shards = executor.shards(huge)
    assert shards[0].stop == (huge * 3 + 2) // 4
    assert shards[-1].stop == huge
