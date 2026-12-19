"""Tests for ATLAS3-070-R2: zero-restart native model hot-swap & clean VRAM release."""

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import atlas.native.runtime.native_hotswap as NH  # noqa: E402
from atlas.native.runtime.native_hotswap import (  # noqa: E402
    ERR_BUSY,
    ERR_INVALID,
    ERR_NO_ACTIVE,
    ERR_VRAM_LEAK,
    HotSwapError,
    NativeHotSwap,
    NativeModel,
    SimulatedVramAllocator,
    VramBlock,
    VramExhausted,
)


def make_loader(*sizes, tag="weights"):
    def loader(label, alloc):
        blocks = [alloc.alloc(sz, tag=tag, label=label) for sz in sizes]
        return NativeModel(label=label, payload=f"payload:{label}", blocks=blocks)
    return loader


def wait_for(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


# ---- allocator ---------------------------------------------------------------

def test_allocator_alloc_free_accounting_and_peak():
    a = SimulatedVramAllocator(1000)
    assert a.is_clean()
    b1 = a.alloc(300, tag="w", label="m1")
    b2 = a.alloc(200, tag="w", label="m1")
    assert b1.block_id != b2.block_id
    st = a.stats()
    assert st["used_bytes"] == 500 and st["peak_bytes"] == 500 and st["live_blocks"] == 2
    a.free(b1)
    st = a.stats()
    assert st["used_bytes"] == 200 and st["peak_bytes"] == 500
    assert st["total_allocated"] == 500 and st["total_freed"] == 300
    assert not a.is_clean()
    a.free(b2)
    assert a.is_clean() and a.stats()["used_bytes"] == 0


def test_allocator_exhaustion_does_not_leak():
    a = SimulatedVramAllocator(100)
    a.alloc(60)
    with pytest.raises(VramExhausted, match="VRAM exhausted"):
        a.alloc(50)
    st = a.stats()
    assert st["used_bytes"] == 60 and st["live_blocks"] == 1
    a.alloc(40)  # exact fit still works


def test_allocator_rejects_double_free_and_unknown_block():
    a = SimulatedVramAllocator(100)
    b = a.alloc(10)
    a.free(b)
    with pytest.raises(HotSwapError):
        a.free(b)
    with pytest.raises(HotSwapError):
        a.free("not-a-block")


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "10"])
def test_allocator_rejects_invalid_alloc_and_capacity(bad):
    with pytest.raises(HotSwapError):
        SimulatedVramAllocator(bad)
    a = SimulatedVramAllocator(100)
    with pytest.raises(HotSwapError):
        a.alloc(bad)


def test_allocator_checkpoint_and_rollback():
    a = SimulatedVramAllocator(500)
    keep = a.alloc(100, label="old")
    cp = a.checkpoint()
    a.alloc(50)
    a.alloc(75)
    a.alloc(25)
    count, nbytes = a.rollback(cp)
    assert (count, nbytes) == (3, 150)
    live = a.live_blocks()
    assert [b.block_id for b in live] == [keep.block_id]
    assert a.stats()["used_bytes"] == 100
    assert a.rollback(cp) == (0, 0)


def test_native_model_validation_and_vram_bytes():
    a = SimulatedVramAllocator(100)
    blocks = [a.alloc(30), a.alloc(20)]
    m = NativeModel(label="m1", payload=object(), blocks=blocks)
    assert m.vram_bytes == 50
    assert isinstance(m.blocks, tuple)
    with pytest.raises(HotSwapError):
        NativeModel(label="  ", payload=None)
    assert NativeModel(label="empty", payload=1).vram_bytes == 0


# ---- manager setup & initial load ---------------------------------------------

def test_manager_rejects_invalid_constructor_and_loader_args():
    with pytest.raises(HotSwapError):
        NativeHotSwap(object())
    hs = NativeHotSwap(SimulatedVramAllocator(100))
    with pytest.raises(HotSwapError):
        hs.load_initial("", make_loader(10))
    with pytest.raises(HotSwapError):
        hs.load_initial("m1", "not-callable")


def test_initial_load_then_acquire_serves_payload():
    a = SimulatedVramAllocator(100)
    hs = NativeHotSwap(a)
    assert hs.phase == "empty" and hs.active_label is None
    with pytest.raises(HotSwapError) as exc:
        with hs.acquire():
            pass
    assert exc.value.code == ERR_NO_ACTIVE

    model = hs.load_initial("m1", make_loader(40, 10))
    assert model.label == "m1" and hs.active_label == "m1"
    assert hs.phase == "serving"
    with hs.acquire() as payload:
        assert payload == "payload:m1"
        assert hs.stats()["in_flight_requests"] == 1
    assert hs.stats()["in_flight_requests"] == 0
    stats = hs.stats()
    assert stats["swaps_ok"] == 1 and stats["loaded_bytes"] == 50
    assert stats["freed_bytes"] == 0 and stats["active_vram_bytes"] == 50
    hs.assert_clean()
    assert hs.verify_clean()["leaked_bytes"] == 0
    with pytest.raises(HotSwapError) as exc:
        hs.load_initial("m2", make_loader(10))
    assert exc.value.code == ERR_BUSY


def test_initial_load_failure_rolls_back_and_leaves_clean_empty_manager():
    a = SimulatedVramAllocator(100)
    hs = NativeHotSwap(a)

    def bad_loader(label, alloc):
        alloc.alloc(30, label=label)
        alloc.alloc(20, label=label)
        raise OSError("gguf header corrupt")

    with pytest.raises(HotSwapError, match="initial load failed"):
        hs.load_initial("m1", bad_loader)
    assert hs.phase == "empty" and hs.active_label is None
    assert a.is_clean()
    hist = hs.history
    assert len(hist) == 1 and hist[0].success is False
    assert hist[0].rolled_back_bytes == 50
    assert "gguf header corrupt" in hist[0].error
    assert hs.stats()["swaps_failed"] == 1


# ---- hot swap ------------------------------------------------------------------

def test_hot_swap_when_idle_switches_and_frees_old_vram():
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(200, 100))
    assert a.stats()["used_bytes"] == 300

    outcome = hs.hot_swap("m2", make_loader(150))
    assert outcome.success is True
    assert outcome.label == "m2" and outcome.active_label_after == "m2"
    assert outcome.loaded_bytes == 150 and outcome.freed_bytes == 300
    assert outcome.error is None and outcome.rolled_back_bytes == 0
    assert hs.active_label == "m2"
    assert a.stats()["used_bytes"] == 150
    assert [b.label for b in a.live_blocks()] == ["m2"]
    with hs.acquire() as payload:
        assert payload == "payload:m2"
    stats = hs.stats()
    assert stats["swaps_ok"] == 2 and stats["freed_bytes"] == 300
    assert stats["active_vram_bytes"] == 150
    assert len(hs.history) == 2
    hs.assert_clean()


def test_hot_swap_requires_active_model_and_rejects_empty_label():
    hs = NativeHotSwap(SimulatedVramAllocator(100))
    with pytest.raises(HotSwapError) as exc:
        hs.hot_swap("m2", make_loader(10))
    assert exc.value.code == ERR_NO_ACTIVE
    hs.load_initial("m1", make_loader(10))
    with pytest.raises(HotSwapError):
        hs.hot_swap("   ", make_loader(10))


def test_reswapping_same_label_loads_fresh_instance_and_frees_old():
    a = SimulatedVramAllocator(500)
    hs = NativeHotSwap(a)
    m1 = hs.load_initial("qwen", make_loader(100))
    old_ids = [b.block_id for b in m1.blocks]
    outcome = hs.hot_swap("qwen", make_loader(120))
    assert outcome.success and outcome.loaded_bytes == 120 and outcome.freed_bytes == 100
    live = a.live_blocks()
    assert len(live) == 1 and live[0].block_id not in old_ids
    assert a.stats()["used_bytes"] == 120


def test_hot_swap_loader_exception_rolls_back_partial_vram():
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(200))

    def bad_loader(label, alloc):
        alloc.alloc(300, tag="weights", label=label)
        alloc.alloc(100, tag="kv", label=label)
        raise RuntimeError("tensor count mismatch")

    outcome = hs.hot_swap("m2", bad_loader)
    assert outcome.success is False
    assert outcome.active_label_after == "m1"
    assert outcome.rolled_back_bytes == 400
    assert "tensor count mismatch" in outcome.error
    assert outcome.loaded_bytes == 0
    assert a.stats()["used_bytes"] == 200
    assert [b.label for b in a.live_blocks()] == ["m1"]
    assert hs.active_label == "m1"
    assert hs.stats()["swaps_failed"] == 1
    with hs.acquire() as payload:
        assert payload == "payload:m1"
    hs.assert_clean()


@pytest.mark.parametrize("bad_return", [
    None,
    "not-a-model",
    NativeModel(label="other-label", payload="x", blocks=()),
])
def test_hot_swap_rejects_invalid_loader_result(bad_return):
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100))

    def weird_loader(label, alloc):
        alloc.alloc(50, label=label)
        return bad_return

    outcome = hs.hot_swap("m2", weird_loader)
    assert outcome.success is False
    assert outcome.rolled_back_bytes == 50
    assert hs.active_label == "m1"
    assert a.stats()["used_bytes"] == 100
    hs.assert_clean()


def test_hot_swap_vram_exhaustion_rolls_back_and_keeps_old_model():
    a = SimulatedVramAllocator(250)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(200))

    def big_loader(label, alloc):
        alloc.alloc(30, label=label)   # fits (remaining 50)
        alloc.alloc(100, label=label)  # exceeds remaining 20 -> VramExhausted
        return NativeModel(label=label, payload="never", blocks=())

    outcome = hs.hot_swap("m2", big_loader)
    assert outcome.success is False
    assert "VramExhausted" in outcome.error
    assert outcome.rolled_back_bytes == 30
    assert a.stats()["used_bytes"] == 200
    assert hs.active_label == "m1"
    hs.assert_clean()


# ---- concurrency & lease deferral ---------------------------------------------

def test_old_model_keeps_serving_while_replacement_loads_and_busy_is_rejected():
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100))
    gate = threading.Event()
    entered = threading.Event()

    def slow_loader(label, alloc):
        entered.set()
        assert gate.wait(timeout=3.0), "test gate was never released"
        return make_loader(150)(label, alloc)

    result = {}

    def run_swap():
        result["outcome"] = hs.hot_swap("m2", slow_loader)

    thread = threading.Thread(target=run_swap)
    thread.start()
    assert entered.wait(timeout=3.0)
    assert hs.is_swapping and hs.phase == "loading"
    # old model still serves new requests during the load
    with hs.acquire() as payload:
        assert payload == "payload:m1"
    with pytest.raises(HotSwapError) as exc:
        hs.hot_swap("m3", make_loader(10))
    assert exc.value.code == ERR_BUSY
    gate.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    outcome = result["outcome"]
    assert outcome.success is True and outcome.active_label_after == "m2"
    assert hs.phase == "serving" and hs.active_label == "m2"
    assert a.stats()["used_bytes"] == 150
    hs.assert_clean()


def test_inflight_request_defers_old_vram_release_until_lease_ends():
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    old = hs.load_initial("m1", make_loader(120, 80))
    old_ids = {b.block_id for b in old.blocks}

    lease = hs.acquire()
    assert lease.__enter__() == "payload:m1"
    outcome = hs.hot_swap("m2", make_loader(90))
    assert outcome.success is True
    assert outcome.freed_bytes == 0  # old model still in use -> deferred
    assert hs.active_label == "m2"
    live_ids = {b.block_id for b in a.live_blocks()}
    assert old_ids <= live_ids  # old blocks still resident
    assert a.stats()["used_bytes"] == 200 + 90  # old (200) and new (90) coexist
    assert hs.stats()["in_flight_requests"] == 1

    lease.__exit__(None, None, None)
    live_ids = {b.block_id for b in a.live_blocks()}
    assert not (old_ids & live_ids)
    assert a.stats()["used_bytes"] == 90
    assert hs.stats()["in_flight_requests"] == 0
    assert hs.stats()["freed_bytes"] == 200
    hs.assert_clean()


def test_multiple_leases_on_old_model_release_only_after_last_exit():
    a = SimulatedVramAllocator(1000)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100))
    l1, l2 = hs.acquire(), hs.acquire()
    assert l1.__enter__() == "payload:m1"
    assert l2.__enter__() == "payload:m1"
    outcome = hs.hot_swap("m2", make_loader(60))
    assert outcome.freed_bytes == 0
    assert a.stats()["used_bytes"] == 160
    l1.__exit__(None, None, None)
    assert a.stats()["used_bytes"] == 160  # l2 still holds old model
    l2.__exit__(None, None, None)
    assert a.stats()["used_bytes"] == 60
    hs.assert_clean()


# ---- shutdown & verification --------------------------------------------------

def test_shutdown_frees_active_vram_when_idle():
    a = SimulatedVramAllocator(500)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100, 50))
    freed = hs.shutdown()
    assert freed == 150
    assert hs.active_label is None and hs.phase == "empty"
    assert a.is_clean()
    with pytest.raises(HotSwapError) as exc:
        with hs.acquire():
            pass
    assert exc.value.code == ERR_NO_ACTIVE
    assert hs.shutdown() == 0


def test_shutdown_with_inflight_lease_releases_when_lease_exits():
    a = SimulatedVramAllocator(500)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100))
    lease = hs.acquire()
    lease.__enter__()
    assert hs.shutdown() == 0
    assert hs.active_label is None
    assert a.stats()["used_bytes"] == 100
    lease.__exit__(None, None, None)
    assert a.is_clean()
    hs.assert_clean()


def test_verify_clean_detects_stray_allocation_and_assert_clean_raises():
    a = SimulatedVramAllocator(500)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(100))
    a.alloc(64, tag="stray")
    report = hs.verify_clean()
    assert report["leaked_blocks"] == 1
    assert report["leaked_bytes"] == 64
    assert report["live_bytes"] == 164 and report["active_vram_bytes"] == 100
    with pytest.raises(HotSwapError) as exc:
        hs.assert_clean()
    assert exc.value.code == ERR_VRAM_LEAK


def test_release_errors_are_recorded_without_stopping_other_blocks():
    class FaultyAllocator(SimulatedVramAllocator):
        def __init__(self, cap):
            super().__init__(cap)
            self.failed_once = False

        def free(self, block):
            if block.tag == "bad" and not self.failed_once:
                self.failed_once = True
                raise RuntimeError("free rejected")
            super().free(block)

    a = FaultyAllocator(500)
    hs = NativeHotSwap(a)
    hs.load_initial("m1", make_loader(40, 60, tag="bad"))
    outcome = hs.hot_swap("m2", make_loader(50, tag="weights"))
    assert outcome.success is True
    # the first old block failed to free, the second was freed and old slot retired
    assert len(hs.release_errors) == 1
    assert "free rejected" in hs.release_errors[0]
    report = hs.verify_clean()
    assert report["leaked_bytes"] == 40


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-070-R2 PASS")
    raise SystemExit(code)
