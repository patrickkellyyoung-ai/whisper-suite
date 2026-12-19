"""Tests for the idle buffer-trim saver, including real WebGPU buffer creation and destroy."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import idle_vram_saver as S  # noqa: E402


class FakeClock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def _saver(idle=10.0):
    clock = FakeClock()
    released = []
    s = S.IdleVramSaver(idle, clock=clock)
    s.register("p", factory=lambda: object(), release=lambda b: released.append(b))
    return s, clock, released


class PoolTests(unittest.TestCase):
    def test_acquire_allocates_once_and_reuses(self):
        s, _, _ = _saver()
        a = s.acquire("p")
        b = s.acquire("p")
        self.assertIs(a, b)
        self.assertEqual(s.stats("p")["allocations"], 1)

    def test_not_released_before_idle_period(self):
        s, clock, released = _saver(10.0)
        s.acquire("p")
        clock.t = 9.9
        self.assertEqual(s.sweep(), [])
        self.assertTrue(s.is_resident("p"))
        self.assertEqual(released, [])

    def test_released_exactly_at_idle_period(self):
        s, clock, released = _saver(10.0)
        s.acquire("p")
        clock.t = 10.0
        self.assertEqual(s.sweep(), ["p"])
        self.assertFalse(s.is_resident("p"))
        self.assertEqual(len(released), 1)

    def test_use_resets_idle_clock(self):
        s, clock, _ = _saver(10.0)
        s.acquire("p")
        clock.t = 8.0
        s.acquire("p")
        clock.t = 15.0
        self.assertEqual(s.sweep(), [])

    def test_touch_resets_idle_clock_without_allocating(self):
        s, clock, _ = _saver(10.0)
        s.acquire("p")
        clock.t = 8.0
        s.touch("p")
        clock.t = 15.0
        self.assertEqual(s.sweep(), [])

    def test_touch_does_not_reallocate_released_pool(self):
        s, clock, _ = _saver(10.0)
        s.acquire("p")
        clock.t = 20.0
        s.sweep()
        s.touch("p")
        self.assertFalse(s.is_resident("p"))
        self.assertEqual(s.stats("p")["allocations"], 1)

    def test_reacquire_after_release_reallocates(self):
        s, clock, _ = _saver(10.0)
        first = s.acquire("p")
        clock.t = 20.0
        s.sweep()
        second = s.acquire("p")
        self.assertIsNot(first, second)
        self.assertEqual(s.stats("p"), {"resident": True, "allocations": 2, "releases": 1})

    def test_sweep_only_releases_idle_pools(self):
        clock = FakeClock()
        s = S.IdleVramSaver(10.0, clock=clock)
        s.register("a", factory=lambda: 1, release=lambda b: None)
        s.register("b", factory=lambda: 2, release=lambda b: None)
        s.acquire("a")
        clock.t = 6.0
        s.acquire("b")
        clock.t = 12.0
        self.assertEqual(s.sweep(), ["a"])
        self.assertTrue(s.is_resident("b"))

    def test_unknown_pool_rejected(self):
        s, _, _ = _saver()
        with self.assertRaises(KeyError):
            s.acquire("nope")

    def test_duplicate_registration_rejected(self):
        s, _, _ = _saver()
        with self.assertRaises(ValueError):
            s.register("p", factory=lambda: 0, release=lambda b: None)

    def test_negative_idle_rejected(self):
        with self.assertRaises(ValueError):
            S.IdleVramSaver(-1.0)


class RealGpuBufferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import wgpu

            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            cls.device = adapter.request_device_sync()
            cls.wgpu = wgpu
        except Exception as exc:  # noqa: BLE001 - host without a WebGPU adapter
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def test_real_buffers_are_destroyed_when_idle(self):
        clock = FakeClock()
        saver = S.IdleVramSaver(5.0, clock=clock)
        dev, wgpu = self.device, self.wgpu
        created = []

        def factory():
            buf = dev.create_buffer(size=4 * 1024 * 1024,
                                    usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)
            created.append(buf)
            return buf

        saver.register("kv", factory=factory, release=lambda b: b.destroy())
        buf = saver.acquire("kv")
        self.assertEqual(buf.size, 4 * 1024 * 1024)
        clock.t = 6.0
        self.assertEqual(saver.sweep(), ["kv"])
        self.assertFalse(saver.is_resident("kv"))
        again = saver.acquire("kv")
        self.assertEqual(again.size, 4 * 1024 * 1024)
        self.assertEqual(len(created), 2)

    def test_real_buffer_roundtrip_after_reallocation(self):
        clock = FakeClock()
        saver = S.IdleVramSaver(1.0, clock=clock)
        dev, wgpu = self.device, self.wgpu
        import numpy as np

        def factory():
            return dev.create_buffer_with_data(data=np.arange(16, dtype=np.uint32).tobytes(),
                                               usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC)

        saver.register("v", factory=factory, release=lambda b: b.destroy())
        buf = saver.acquire("v")
        self.assertEqual(np.frombuffer(bytes(dev.queue.read_buffer(buf)), np.uint32)[5], 5)
        clock.t = 2.0
        saver.sweep()
        buf2 = saver.acquire("v")
        self.assertEqual(np.frombuffer(bytes(dev.queue.read_buffer(buf2)), np.uint32)[5], 5)


def main() -> int:
    suite = unittest.TestSuite()
    for case in (PoolTests, RealGpuBufferTests):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(case))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("IDLE_VRAM_SAVER_TESTS: PASS")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
