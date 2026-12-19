import gc
import io
import sys
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.runtime.memory import HeapRef, MemoryError_, MemoryTracker


def test_real_python_objects_not_retained_after_scope_exit():
    class Payload:
        pass

    tracker = MemoryTracker()
    with tracker.scope("guest") as region:
        payload = Payload()
        weak = weakref.ref(payload)
        reference = region.allocate(payload, size=32)
        del payload
        assert weak() is reference.get()
        assert tracker.stats.live_objects == 1 and tracker.stats.live_bytes == 32
    gc.collect()
    assert weak() is None
    assert tracker.stats.live_objects == tracker.stats.live_references == tracker.stats.live_bytes == 0
    tracker.assert_no_leaks()
    with pytest.raises(MemoryError_) as caught:
        reference.get()
    assert caught.value.code == "USE_AFTER_RELEASE"


def test_retained_reference_survives_scope_then_last_release_finalizes_once():
    tracker, closed = MemoryTracker(), []
    stream = io.BytesIO(b"real resource")
    with tracker.scope("file") as region:
        initial = region.allocate(stream, size=13, finalizer=lambda value: (value.close(), closed.append("file")))
        retained = initial.retain()
        assert tracker.stats.live_references == 2
    assert not stream.closed and retained.get().read() == b"real resource"
    leak = tracker.leaks()[0]
    assert leak.id == retained.id and leak.label == "file" and leak.references == 1
    with pytest.raises(MemoryError_) as caught:
        tracker.assert_no_leaks()
    assert caught.value.code == "LEAK_DETECTED"
    retained.release()
    assert stream.closed and closed == ["file"]
    tracker.assert_no_leaks()
    with pytest.raises(MemoryError_) as caught:
        retained.release()
    assert caught.value.code == "DOUBLE_RELEASE"
    assert closed == ["file"]


def test_nested_regions_cleanup_reverse_order_on_real_body_exception():
    tracker, dropped = MemoryTracker(), []
    failure = ValueError("guest failure")
    with pytest.raises(ValueError) as caught:
        with tracker.scope("outer") as outer:
            outer.allocate("first", size=10, finalizer=dropped.append)
            with tracker.scope("inner") as inner:
                inner.allocate("second", size=20, finalizer=dropped.append)
                inner.allocate("third", size=30, finalizer=dropped.append)
                raise failure
    assert caught.value is failure and dropped == ["third", "second", "first"]
    assert tracker.stats.allocated == tracker.stats.freed == 3
    assert tracker.stats.peak_bytes == 60 and tracker.stats.live_bytes == 0
    tracker.assert_no_leaks()


def test_failing_finalizer_still_releases_all_others_without_swallowing_error():
    tracker, dropped = MemoryTracker(), []
    failure = OSError("close failed")

    def fail(value):
        dropped.append(value)
        raise failure

    with pytest.raises(OSError) as caught:
        with tracker.scope() as region:
            region.allocate("last", finalizer=dropped.append)
            region.allocate("bad", finalizer=fail)
            region.allocate("first", finalizer=dropped.append)
    assert caught.value is failure and dropped == ["first", "bad", "last"]
    assert tracker.stats.allocated == tracker.stats.freed == 3
    tracker.assert_no_leaks()


def test_explicit_release_in_region_is_not_a_double_drop():
    tracker, dropped = MemoryTracker(), []
    with tracker.scope() as region:
        reference = region.allocate("released", finalizer=dropped.append)
        reference.release()
        assert dropped == ["released"]
        with pytest.raises(MemoryError_, match="released"):
            reference.retain()
    assert dropped == ["released"] and tracker.stats.freed == 1


def test_concurrent_distinct_references_have_one_last_release_and_exact_stats():
    tracker, finalized = MemoryTracker(), []
    initial = tracker.allocate({"real": "payload"}, size=48, finalizer=finalized.append)
    references = [initial.retain() for _ in range(100)]
    initial.release()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda reference: reference.release(), references))
    assert finalized == [{"real": "payload"}]
    assert tracker.stats.live_objects == tracker.stats.live_bytes == tracker.stats.live_references == 0
    assert tracker.stats.allocated == tracker.stats.freed == 1


def test_closed_region_and_invalid_sizes_fail_without_allocating():
    tracker = MemoryTracker()
    region = tracker.scope()
    with pytest.raises(MemoryError_, match="active"):
        region.allocate("before enter")
    with region:
        for size in (-1, True, 1.5):
            with pytest.raises(MemoryError_):
                region.allocate("invalid", size=size)
        with pytest.raises(MemoryError_):
            region.allocate("invalid label", label=False)
    with pytest.raises(MemoryError_, match="active"):
        region.allocate("after exit")
    with pytest.raises(MemoryError_, match="reentered"):
        with region:
            region.allocate("unreachable")
    assert tracker.stats.allocated == 0


def test_unaccounted_reference_cannot_release_an_existing_allocation():
    tracker = MemoryTracker()
    reference = tracker.allocate("owned")
    with pytest.raises(MemoryError_) as caught:
        HeapRef(tracker, reference.id)
    assert caught.value.code == "INVALID_HANDLE"
    assert tracker.stats.live_references == 1 and reference.get() == "owned"
    reference.release()
    tracker.assert_no_leaks()


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_079_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
