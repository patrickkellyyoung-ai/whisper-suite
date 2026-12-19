"""SILICON-002 acceptance: CUDA stream pool + async event sync, real GPU work.

Runs real NVRTC-compiled kernels on live CUDA hardware via atlas.silicon.nvrtc_driver.
Pytest-free: prints a PASS line and exits non-zero on any failure.
"""
import ctypes
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.nvrtc_driver import get_driver  # noqa: E402
from atlas.silicon.streams import MultiGpuStreams, StreamPool  # noqa: E402

KERNELS = r"""
extern "C" __global__ void fill(float* p, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = v;
}
extern "C" __global__ void add_const(float* p, float v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = p[i] + v;
}
"""

N = 1 << 20
BLOCK = (256, 1, 1)
GRID = ((N + 255) // 256, 1, 1)


def _launch(drv, fn, stream_ptr, tensor, value):
    drv.launch(fn, GRID, BLOCK, [tensor, ctypes.c_float(value), ctypes.c_int32(N)], stream_ptr=stream_ptr)


def test_acquire_round_robin():
    with StreamPool(device_idx=0, size=3) as p:
        got = [p.acquire() for _ in range(7)]
        assert got == [0, 1, 2, 0, 1, 2, 0], got
        assert p.stream_ptr(0) != 0


def test_invalid_size_rejected():
    try:
        StreamPool(device_idx=0, size=0)
    except ValueError:
        return
    raise AssertionError("size=0 must raise ValueError")


def test_closed_pool_raises():
    p = StreamPool(device_idx=0, size=1)
    p.close()
    try:
        p.acquire()
    except RuntimeError:
        return
    raise AssertionError("closed pool must raise RuntimeError")


def test_cross_stream_event_ordering_on_gpu():
    """stream A: fill(7.0); event; stream B waits on event then adds 5.0.
    Result must be 12.0 everywhere. Without the wait this would race."""
    drv = get_driver()
    fill = drv.get_function(KERNELS, "fill", device_idx=0)
    addk = drv.get_function(KERNELS, "add_const", device_idx=0)
    t = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    with StreamPool(device_idx=0, size=2) as p:
        a, b = 0, 1
        _launch(drv, fill, p.stream_ptr(a), t, 7.0)
        ev = p.record(a)
        p.wait(b, ev)
        _launch(drv, addk, p.stream_ptr(b), t, 5.0)
        p.synchronize(b)
        torch.cuda.synchronize(0)
        vals = t.cpu()
        assert float(vals.min()) == 12.0 and float(vals.max()) == 12.0, (
            float(vals.min()), float(vals.max()))


def test_event_query_and_sync():
    drv = get_driver()
    fill = drv.get_function(KERNELS, "fill", device_idx=0)
    t = torch.zeros(N, dtype=torch.float32, device="cuda:0")
    with StreamPool(device_idx=0, size=1) as p:
        _launch(drv, fill, p.stream_ptr(0), t, 3.0)
        ev = p.record(0)
        p.synchronize_event(ev)
        assert p.query_event(ev) is True
        assert float(t.cpu()[0]) == 3.0


def test_multi_gpu_both_devices_independent():
    if torch.cuda.device_count() < 2:
        raise AssertionError(f"need >=2 CUDA devices, found {torch.cuda.device_count()}")
    drv = get_driver()
    results = {}
    with MultiGpuStreams(device_indices=[0, 1], size_per_device=2) as mg:
        for dev, val in ((0, 2.0), (1, 9.0)):
            fn = drv.get_function(KERNELS, "fill", device_idx=dev)
            t = torch.zeros(N, dtype=torch.float32, device=f"cuda:{dev}")
            pool = mg.pool(dev)
            _launch(drv, fn, pool.stream_ptr(0), t, val)
            pool.synchronize(0)
            torch.cuda.synchronize(dev)
            results[dev] = float(t.cpu()[N - 1])
    assert results == {0: 2.0, 1: 9.0}, results


TESTS = [
    test_acquire_round_robin,
    test_invalid_size_rejected,
    test_closed_pool_raises,
    test_cross_stream_event_ordering_on_gpu,
    test_event_query_and_sync,
    test_multi_gpu_both_devices_independent,
]

import unittest  # noqa: E402


class Silicon002StreamsTest(unittest.TestCase):
    def test_acquire_round_robin(self):
        test_acquire_round_robin()

    def test_invalid_size_rejected(self):
        test_invalid_size_rejected()

    def test_closed_pool_raises(self):
        test_closed_pool_raises()

    def test_cross_stream_event_ordering_on_gpu(self):
        test_cross_stream_event_ordering_on_gpu()

    def test_event_query_and_sync(self):
        test_event_query_and_sync()

    def test_multi_gpu_both_devices_independent(self):
        test_multi_gpu_both_devices_independent()


if __name__ == "__main__":
    failed = []
    for fn in TESTS:
        try:
            fn()
            print(f"ok   {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}: {e}")
    total = len(TESTS)
    passed = total - len(failed)
    print(f"WHISP SILICON-002 streams: PASS {passed}/{total} checks")
    sys.exit(1 if failed else 0)
