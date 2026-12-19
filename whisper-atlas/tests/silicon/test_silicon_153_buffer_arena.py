"""SILICON-153: real GPU arena uploads, reuse and joined asynchronous readbacks."""
from pathlib import Path
import sys
import threading

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.universal_router import _VECTOR_ADD_WGSL
from atlas.silicon.wgpu.adapters import open_adapter
from atlas.silicon.wgpu.buffer_arena import BufferArena


@pytest.mark.parametrize("vendor", ["NVIDIA", "Intel"])
@pytest.mark.parametrize("backend", ["vulkan", "dx12"])
def test_real_staging_ring_compute_async_read_and_reuse(vendor, backend):
    driver = open_adapter(backend, vendor=vendor)
    with BufferArena(driver, budget_bytes=4096, staging_bytes=64) as arena:
        lhs = np.linspace(-2, 8, 131, dtype=np.float32)
        rhs = np.linspace(3, -5, 131, dtype=np.float32)
        a, b, out = [arena.allocate(lhs.nbytes) for _ in range(3)]
        arena.upload(a, lhs)
        arena.upload(b, rhs)
        driver.dispatch(driver.compile_compute(_VECTOR_ADD_WGSL), [a.buffer, b.buffer, out.buffer],
                        (3, 1, 1))
        result = arena.read_async(out, np.float32, lhs.shape).result(timeout=30)
        np.testing.assert_array_equal(result, lhs + rhs)
        allocated = arena.allocated_bytes
        arena.release(out)
        reused = arena.allocate(lhs.nbytes)
        assert reused.buffer is out.buffer
        assert reused.token != out.token
        assert arena.allocated_bytes == allocated
        with pytest.raises(ValueError, match="released"):
            arena.release(out)
        with pytest.raises(MemoryError, match="budget"):
            arena.allocate(4096)
        print("live staging/readback arena:", driver.info, allocated)
    assert arena.allocated_bytes == 0
    assert not any(t.name.startswith("silicon-readback") for t in threading.enumerate())


def test_pending_reads_cannot_recycle_or_overwrite_and_errors_propagate():
    driver = open_adapter()
    with BufferArena(driver, budget_bytes=1024, staging_bytes=16, max_pending=1) as arena:
        array = np.array([2, 3], dtype=np.float32)
        lease = arena.allocate(array.nbytes)
        arena.upload(lease, array)
        with arena._lock:
            future = arena.read_async(lease, np.float32, array.shape)
            with pytest.raises(RuntimeError, match="pending"):
                arena.release(lease)
            with pytest.raises(RuntimeError, match="overwrite"):
                arena.upload(lease, array)
            with pytest.raises(RuntimeError, match="capacity"):
                arena.read_async(lease, np.float32, array.shape)
        np.testing.assert_array_equal(future.result(timeout=30), array)
        failed = arena.read_async(lease, np.float32, (100,))
        with pytest.raises(ValueError, match="match"):
            failed.result(timeout=30)
        arena.release(lease)
    with pytest.raises(RuntimeError, match="closed"):
        arena.allocate(4)


def test_invalid_budget_and_foreign_leases():
    driver = open_adapter()
    with pytest.raises(MemoryError, match="staging"):
        BufferArena(driver, budget_bytes=4, staging_bytes=16)
    with BufferArena(driver, budget_bytes=1024, staging_bytes=16) as left:
        with BufferArena(driver, budget_bytes=1024, staging_bytes=16) as right:
            foreign = left.allocate(8)
            with pytest.raises(ValueError, match="foreign"):
                right.release(foreign)
            with pytest.raises(ValueError, match="positive"):
                left.allocate(0)
            with pytest.raises(ValueError, match="match"):
                left.upload(foreign, np.zeros(100, dtype=np.float32))


def test_cancelled_queued_read_unpins_and_free_buffers_can_be_evicted():
    with BufferArena(open_adapter(), budget_bytes=64, staging_bytes=4,
                     readback_workers=1, max_pending=2) as arena:
        lease = arena.allocate(8)
        arena.upload(lease, np.array([2, 3], dtype=np.float32))
        with arena._lock:
            first = arena.read_async(lease, np.float32, (2,))
            queued = arena.read_async(lease, np.float32, (2,))
            assert queued.cancel()
        np.testing.assert_array_equal(first.result(timeout=30), [2, 3])
        arena.release(lease)
        large = arena.allocate(56)
        assert large.capacity == 56
        assert arena.allocated_bytes == 64
