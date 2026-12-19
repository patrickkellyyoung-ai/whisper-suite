"""Memory reservation, device-loss, and CPU failover tests."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.wgpu.oom_guard import WgpuOOMGuard, WgpuUnavailable, classify_device_error


def test_reservations_enforce_budget_and_release_exactly():
    guard = WgpuOOMGuard(max_bytes=100)
    guard.reserve(60)
    assert guard.reserved_bytes == 60
    try:
        guard.reserve(41)
    except WgpuUnavailable as exc:
        assert "budget exceeded" in str(exc)
    else:
        raise AssertionError("reservation over device budget must fail")
    guard.release(20)
    assert guard.reserved_bytes == 40
    try:
        guard.release(41)
    except ValueError:
        pass
    else:
        raise AssertionError("release cannot exceed reservation")


def test_oom_and_device_loss_fall_back_and_report_health():
    failures = []
    guard = WgpuOOMGuard(device_name="adapter-0", max_bytes=1024,
                         cpu_fallback=lambda x: x * 2, on_failure=failures.append)
    out = guard.run(lambda _x: (_ for _ in ()).throw(MemoryError("allocation failed")),
                    21, fallback_args=(21,))
    assert out == 42 and failures[0].kind == "oom"
    out = guard.run(lambda: (_ for _ in ()).throw(RuntimeError("device lost during submit")),
                    fallback_args=(5,))
    assert out == 10 and guard.device_lost
    assert failures[1].kind == "device_lost"
    assert guard.run(lambda: 0, fallback_args=(7,)) == 14


def test_non_device_errors_propagate_and_classifier_distinguishes():
    guard = WgpuOOMGuard(max_bytes=10, cpu_fallback=lambda: "fallback")
    assert classify_device_error(RuntimeError("shader validation error")) == "other"
    try:
        guard.run(lambda: (_ for _ in ()).throw(ValueError("bad WGSL")))
    except ValueError as exc:
        assert str(exc) == "bad WGSL"
    else:
        raise AssertionError("validation errors must not be hidden by CPU fallback")


def test_buffer_allocation_reserves_and_rolls_back_on_failure():
    class Driver:
        def create_storage_buffer(self, data, read_only=True):
            assert data == [1, 2] and read_only
            return "buffer"
    guard = WgpuOOMGuard(max_bytes=16)
    assert guard.create_storage_buffer(Driver(), [1, 2], nbytes=8) == "buffer"
    assert guard.reserved_bytes == 8
    class Failing:
        def create_storage_buffer(self, *args, **kwargs):
            raise MemoryError("out of memory")
    fallback = WgpuOOMGuard(max_bytes=16, cpu_fallback=lambda: "cpu-buffer")
    assert fallback.create_storage_buffer(Failing(), [1], nbytes=8) == "cpu-buffer"
    assert fallback.reserved_bytes == 0


def main():
    test_reservations_enforce_budget_and_release_exactly()
    test_oom_and_device_loss_fall_back_and_report_health()
    test_non_device_errors_propagate_and_classifier_distinguishes()
    test_buffer_allocation_reserves_and_rolls_back_on_failure()
    print("SILICON-159 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
