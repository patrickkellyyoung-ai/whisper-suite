"""Actual CUDA/pinned-memory swap and bit-exact restore checks (ATLAS-411)."""
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.kv.kv_swapper import KVSwapper

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires actual CUDA")


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.int8])
def test_bit_exact_restore_and_actual_freed_gpu_bytes(dtype):
    manager = KVSwapper(4 * 1024 ** 2)
    manager.create_session("chat", [(1, 2, 128, 32)] * 2, dtype=dtype)
    with manager.activate("chat") as blocks:
        for block in blocks:
            block.copy_((torch.arange(block.numel(), device=block.device) % 97).reshape(block.shape))
        expected = tuple(block.cpu() for block in blocks)
    del blocks, block
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    size = manager.status("chat")["nbytes"]
    assert manager.swap("chat")
    assert torch.cuda.memory_allocated() <= before - size
    assert manager.host_bytes == size and manager.status("chat")["pinned"]
    assert not manager.swap("chat")
    with manager.activate("chat") as blocks:
        assert all(block.device.type == "cuda" for block in blocks)
        for actual, reference in zip(blocks, expected):
            assert torch.equal(actual.cpu().view(torch.uint8), reference.view(torch.uint8))
    del blocks, actual
    assert manager.host_bytes == 0 and not manager.restore("chat")
    manager.close_session("chat")
    with pytest.raises(KeyError):
        manager.status("chat")


@requires_cuda
def test_active_session_is_not_evicted_and_idle_clock_is_deterministic():
    clock = [0.0]
    manager = KVSwapper(1024 * 1024, clock=lambda: clock[0])
    manager.create_session("a", [(1, 1, 16, 8)] * 2)
    manager.create_session("b", [(1, 1, 16, 8)] * 2)
    with manager.activate("b") as blocks:
        clock[0] = 10
        assert manager.swap_idle(5) == ["a"]
        with pytest.raises(RuntimeError, match="active"):
            manager.swap("b")
        with pytest.raises(RuntimeError, match="active"):
            manager.close_session("b")
    del blocks
    clock[0] = 15
    assert manager.swap_idle(5) == ["b"]
    with manager.activate("a") as blocks:
        assert manager.status("a")["active"] == 1
        assert not manager.status("a")["swapped"]
    del blocks
    manager.close_session("a")
    manager.close_session("b")
    assert manager.host_bytes == 0


@requires_cuda
def test_pinned_budget_failure_leaves_gpu_cache_unchanged():
    manager = KVSwapper(0)
    manager.create_session("chat", [(1, 1, 16, 8)] * 2)
    with manager.activate("chat") as blocks:
        pointers = tuple(block.data_ptr() for block in blocks)
    del blocks
    with pytest.raises(MemoryError, match="budget"):
        manager.swap("chat")
    assert not manager.status("chat")["swapped"]
    with manager.activate("chat") as blocks:
        assert tuple(block.data_ptr() for block in blocks) == pointers
    del blocks
    manager.close_session("chat")


def test_invalid_session_and_shapes_fail_explicitly():
    manager = KVSwapper(0)
    for shapes in ([], [(0, 1)], [(True, 1)]):
        with pytest.raises(ValueError, match="shapes"):
            manager.create_session("bad", shapes, device="cpu")
    manager.create_session("cpu", [(1, 1)], device="cpu")
    with pytest.raises(ValueError, match="already exists"):
        manager.create_session("cpu", [(1, 1)], device="cpu")
    with pytest.raises(ValueError, match="only CUDA"):
        manager.swap("cpu")
    with pytest.raises(ValueError, match="finite"):
        manager.swap_idle(float("nan"))
    manager.close_session("cpu")


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("ATLAS_411_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
