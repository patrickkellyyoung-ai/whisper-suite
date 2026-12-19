"""Tests for the GPU buffer pool and weight residency (ATLAS3-034)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import weight_pool as wp  # noqa: E402


class FakeBackend:
    """Counts every allocation so tests can prove reuse."""

    def __init__(self):
        self.created = []
        self.writes = []
        self.destroyed = []

    def create(self, size):
        handle = {"size": size, "id": len(self.created)}
        self.created.append(size)
        return handle

    def write(self, handle, data):
        self.writes.append((handle["id"], len(data)))

    def destroy(self, handle):
        self.destroyed.append(handle["id"])


def pool():
    backend = FakeBackend()
    return wp.BufferPool(backend), backend


# ---- size classes ------------------------------------------------------------

@pytest.mark.parametrize("n,expected", [
    (0, 256), (1, 256), (256, 256), (257, 512), (1000, 1024), (4096, 4096), (4097, 8192),
])
def test_size_class_rounds_up_to_power_of_two(n, expected):
    assert wp.size_class(n) == expected


def test_size_class_rejects_negative():
    with pytest.raises(wp.PoolError):
        wp.size_class(-1)


# ---- transient buffers -------------------------------------------------------

def test_first_acquire_creates_a_buffer():
    p, b = pool()
    e = p.acquire(300)
    assert b.created == [512]
    assert e.size == 512
    assert e.in_use is True


def test_release_then_acquire_reuses_without_new_allocation():
    p, b = pool()
    e = p.acquire(300)
    p.release(e)
    again = p.acquire(400)  # same 512 class
    assert b.created == [512]
    assert again.handle is e.handle
    assert p.stats.reused == 1


def test_different_size_classes_do_not_share():
    p, b = pool()
    p.release(p.acquire(100))      # 256 class
    p.acquire(1000)                # 1024 class needs a new buffer
    assert b.created == [256, 1024]


def test_steady_state_makes_no_allocations():
    p, b = pool()
    for _ in range(3):                          # warm-up
        bufs = [p.acquire(5000) for _ in range(4)]
        for e in bufs:
            p.release(e)
    warm = len(b.created)
    for _ in range(50):                         # steady state
        bufs = [p.acquire(5000) for _ in range(4)]
        for e in bufs:
            p.release(e)
    assert len(b.created) == warm


def test_double_release_rejected():
    p, _ = pool()
    e = p.acquire(10)
    p.release(e)
    with pytest.raises(wp.PoolError, match="twice"):
        p.release(e)


def test_foreign_buffer_release_rejected():
    p1, _ = pool()
    p2, _ = pool()
    e = p1.acquire(10)
    with pytest.raises(wp.PoolError, match="does not belong"):
        p2.release(e)


def test_free_count_by_class():
    p, _ = pool()
    a = p.acquire(10)
    b = p.acquire(10)
    p.release(a)
    p.release(b)
    assert p.free_count() == 2
    assert p.free_count(10) == 2
    assert p.free_count(5000) == 0


def test_trim_destroys_only_free_buffers():
    p, b = pool()
    held = p.acquire(10)
    free = p.acquire(10)
    p.release(free)
    n = p.trim()
    assert n == 1
    assert b.destroyed == [free.handle["id"]]
    assert held.in_use is True


# ---- resident weights --------------------------------------------------------

def test_pin_uploads_bytes_and_marks_resident():
    p, b = pool()
    p.pin("blk.0.attn_q", b"\x01" * 700)
    assert p.is_pinned("blk.0.attn_q")
    assert b.writes == [(0, 700)]
    assert p.stats.resident_bytes == 700


def test_repin_same_class_rewrites_without_allocating():
    p, b = pool()
    p.pin("w", b"\x00" * 600)
    p.pin("w", b"\x01" * 650)   # both in 1024 class
    assert len(b.created) == 1
    assert len(b.writes) == 2
    assert p.stats.resident_bytes == 650


def test_repin_different_class_reallocates():
    p, b = pool()
    p.pin("w", b"\x00" * 100)    # 256 class
    p.pin("w", b"\x00" * 900)    # 1024 class
    assert len(b.created) == 2
    assert p.stats.pinned == 1


def test_unpin_returns_buffer_to_free_list():
    p, _ = pool()
    p.pin("w", b"\x00" * 100)
    p.unpin("w")
    assert not p.is_pinned("w")
    assert p.free_count(100) == 1
    assert p.stats.resident_bytes == 0


def test_unpin_unknown_rejected():
    p, _ = pool()
    with pytest.raises(wp.PoolError, match="not pinned"):
        p.unpin("ghost")


def test_pin_empty_name_rejected():
    p, _ = pool()
    with pytest.raises(wp.PoolError):
        p.pin("", b"x")


def test_handle_for_pinned_weight():
    p, _ = pool()
    p.pin("w", b"\x00" * 10)
    assert p.handle_for("w")["size"] == 256


def test_handle_for_unpinned_rejected():
    p, _ = pool()
    with pytest.raises(wp.PoolError):
        p.handle_for("nope")


def test_unpin_then_pin_reuses_buffer_without_creating():
    p, b = pool()
    p.pin("a", b"\x00" * 100)
    p.unpin("a")
    p.pin("b", b"\x00" * 90)      # same 256 class
    assert len(b.created) == 1


def test_many_layers_fit_then_swap_without_growth():
    p, b = pool()
    names = [f"blk.{i}" for i in range(8)]
    for n in names:
        p.pin(n, b"\x00" * 4000)
    created_after_load = len(b.created)
    for n in names:                 # swap every layer to new bytes
        p.pin(n, b"\x01" * 4000)
    assert len(b.created) == created_after_load
    assert p.stats.pinned == 8


# ---- real wgpu backend -------------------------------------------------------

def _gpu_or_skip():
    try:
        import wgpu  # noqa: PLC0415
        if not wgpu.gpu.enumerate_adapters_sync():
            pytest.skip("no wgpu adapter")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"wgpu unavailable: {exc}")


def test_real_gpu_pin_round_trips_bytes():
    _gpu_or_skip()
    backend = wp.open_wgpu_backend()
    p = wp.BufferPool(backend)
    payload = bytes(range(256)) * 4          # 1024 bytes
    p.pin("probe", payload)
    handle = p.handle_for("probe")
    data = bytes(backend._device.queue.read_buffer(handle))
    assert data[:len(payload)] == payload


def test_real_gpu_reuse_keeps_same_buffer():
    _gpu_or_skip()
    backend = wp.open_wgpu_backend()
    p = wp.BufferPool(backend)
    e = p.acquire(1000)
    h = e.handle
    p.release(e)
    e2 = p.acquire(900)
    assert e2.handle is h
    assert p.stats.created == 1
    p.release(e2)


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-034-R2 PASS")
    raise SystemExit(code)
