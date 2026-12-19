"""Tests for atlas/native/runtime/wgpu_cmd_batch.py (ATLAS3-071-R2).

Exercises the batcher both on a mocked device and on the real WebGPU adapter:
multiple dependent compute passes plus a buffer copy are encoded into one
encoder finish and exactly one queue.submit, and the resulting tensors match
the expected numeric values.

Run:  python -I atlas\\native\\runtime\\test_wgpu_cmd_batch.py
Prints: ATLAS3-071-R2_OK
"""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wgpu_cmd_batch as cb  # noqa: E402

DOUBLE_WGSL = """
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 16u) { return; }
    dst[gid.x] = src[gid.x] * 2.0;
}
"""

PLUS_ONE_WGSL = """
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 16u) { return; }
    dst[gid.x] = src[gid.x] + 1.0;
}
"""


class _ProxyQueue:
    def __init__(self, real):
        self._real = real
        self.submit_calls = []
        self.read_calls = 0

    def submit(self, command_buffers):
        self.submit_calls.append(list(command_buffers))
        return self._real.submit(command_buffers)

    def read_buffer(self, *args, **kwargs):
        self.read_calls += 1
        return self._real.read_buffer(*args, **kwargs)


class _ProxyDevice:
    def __init__(self, real):
        self._real = real
        self.queue = _ProxyQueue(real.queue)
        self.encoder_calls = 0

    def create_command_encoder(self, *args, **kwargs):
        self.encoder_calls += 1
        return self._real.create_command_encoder(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._real, name)


class MockDeviceTests(unittest.TestCase):
    def test_flush_empty_is_noop(self):
        d = cb.CommandBatch(object())
        self.assertFalse(d.has_pending)
        self.assertFalse(d.flush())
        self.assertEqual(d.stats.submits, 0)

    def test_invalid_dispatch_arguments(self):
        b = cb.CommandBatch(object())
        with self.assertRaises(cb.BatchError):
            b.dispatch(None, object())
        with self.assertRaises(cb.BatchError):
            b.dispatch(object(), None)
        for wg in ((), (0, 1, 1), (1, -1, 1), (1, 1, 1, 1), (65536, 1, 1)):
            with self.assertRaises(cb.BatchError, msg=str(wg)):
                b.dispatch(object(), object(), wg)
        with self.assertRaises(cb.BatchError):
            b.dispatch_batch([])
        with self.assertRaises(cb.BatchError):
            b.dispatch_batch([(object(), object())])
        self.assertEqual(b.pending, 0)

    def test_invalid_copy_arguments(self):
        class Buf:
            size = 64
        b = cb.CommandBatch(object())
        with self.assertRaises(cb.BatchError):
            b.copy_buffer(None, 0, Buf(), 0, 4)
        with self.assertRaises(cb.BatchError):
            b.copy_buffer(Buf(), 0, None, 0, 4)
        for args in ((-1, 0, 4), (0, -4, 4), (0, 0, 0), (0, 0, 3), (2, 0, 4)):
            with self.assertRaises(cb.BatchError, msg=str(args)):
                b.copy_buffer(Buf(), args[0], Buf(), args[1], args[2])
        with self.assertRaises(cb.BatchError):
            b.copy_buffer(Buf(), 60, Buf(), 0, 8)
        with self.assertRaises(cb.BatchError):
            b.copy_buffer(Buf(), 0, Buf(), 60, 8)
        self.assertEqual(b.pending, 0)

    def test_closed_batch_rejects_operations(self):
        b = cb.CommandBatch(object())
        b.close()
        b.close()
        for fn in (lambda: b.dispatch(object(), object()),
                   lambda: b.dispatch_batch([(object(), object(), (1, 1, 1))]),
                   lambda: b.flush()):
            with self.assertRaises(cb.BatchError):
                fn()

    def test_workgroup_normalisation(self):
        self.assertEqual(cb._check_workgroups((4,)), (4, 1, 1))
        self.assertEqual(cb._check_workgroups([2, 3]), (2, 3, 1))
        self.assertEqual(cb._check_workgroups((2, 3, 4)), (2, 3, 4))


class GpuBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import wgpu  # type: ignore
            adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
            if adapter is None:
                raise cb.BatchError("no adapter")
            cls.wgpu = wgpu
            cls.device = adapter.request_device_sync()
        except Exception as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")
        cls.double_module = cls.device.create_shader_module(code=DOUBLE_WGSL)
        cls.plus_module = cls.device.create_shader_module(code=PLUS_ONE_WGSL)
        cls.double_pipe = cls.device.create_compute_pipeline(
            layout="auto", compute={"module": cls.double_module, "entry_point": "main"})
        cls.plus_pipe = cls.device.create_compute_pipeline(
            layout="auto", compute={"module": cls.plus_module, "entry_point": "main"})

    def _buf(self, size=64, data=None):
        usage = self.wgpu.BufferUsage
        if data is not None:
            return self.device.create_buffer_with_data(
                data=np.ascontiguousarray(data, dtype=np.float32),
                usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST)
        return self.device.create_buffer(
            size=size, usage=usage.STORAGE | usage.COPY_SRC | usage.COPY_DST)

    def _bind(self, pipeline, src, dst):
        entries = [
            {"binding": 0, "resource": {"buffer": src, "offset": 0, "size": src.size}},
            {"binding": 1, "resource": {"buffer": dst, "offset": 0, "size": dst.size}},
        ]
        return self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0), entries=entries)

    def _read(self, buf):
        raw = self.device.queue.read_buffer(buf, 0, 64)
        return np.frombuffer(raw, dtype=np.float32).copy()

    def test_two_dependent_passes_and_copy_in_one_submit(self):
        x = np.arange(16, dtype=np.float32)
        src = self._buf(data=x)
        tmp = self._buf()
        out = self._buf()
        bg1 = self._bind(self.double_pipe, src, tmp)
        bg2 = self._bind(self.plus_pipe, tmp, out)
        proxy = _ProxyDevice(self.device)
        batch = cb.CommandBatch(proxy)
        batch.dispatch(self.double_pipe, bg1, (1, 1, 1))
        batch.dispatch(self.plus_pipe, bg2, (1, 1, 1))
        self.assertTrue(batch.has_pending)
        self.assertTrue(batch.flush())
        stats = batch.stats
        self.assertEqual(stats.dispatches, 2)
        self.assertEqual(stats.passes, 2)
        self.assertEqual(stats.submits, 1)
        self.assertEqual(len(proxy.queue.submit_calls), 1)
        self.assertEqual(len(proxy.queue.submit_calls[0]), 1)
        self.assertEqual(proxy.encoder_calls, 1)
        np.testing.assert_allclose(self._read(out), x * 2.0 + 1.0, atol=1e-6)
        self.assertFalse(batch.has_pending)
        self.assertFalse(batch.flush())          # second flush is a no-op

    def test_dispatch_batch_shares_one_compute_pass(self):
        a = np.arange(16, dtype=np.float32)
        b = a * -3.0
        src_a, dst_a = self._buf(data=a), self._buf()
        src_b, dst_b = self._buf(data=b), self._buf()
        bg_a = self._bind(self.double_pipe, src_a, dst_a)
        bg_b = self._bind(self.double_pipe, src_b, dst_b)
        batch = cb.CommandBatch(self.device)
        batch.dispatch_batch([
            (self.double_pipe, bg_a, (1, 1, 1)),
            (self.double_pipe, bg_b, (1, 1, 1)),
        ])
        self.assertTrue(batch.flush())
        self.assertEqual(batch.stats.passes, 1)
        self.assertEqual(batch.stats.dispatches, 2)
        self.assertEqual(batch.stats.submits, 1)
        np.testing.assert_allclose(self._read(dst_a), a * 2.0, atol=1e-6)
        np.testing.assert_allclose(self._read(dst_b), b * 2.0, atol=1e-6)

    def test_copy_buffer_inside_batch_and_offset_copy(self):
        x = np.arange(16, dtype=np.float32)
        src = self._buf(data=x)
        tmp = self._buf()
        out = self._buf()
        final = self._buf()
        bg = self._bind(self.double_pipe, src, tmp)
        batch = cb.CommandBatch(self.device)
        batch.dispatch(self.double_pipe, bg, (1, 1, 1))
        batch.copy_buffer(tmp, 0, out, 0, 64)
        # Copy only two floats from out offset 8 bytes into final offset 16.
        batch.copy_buffer(out, 8, final, 16, 8)
        self.assertTrue(batch.flush())
        stats = batch.stats
        self.assertEqual(stats.copies, 2)
        self.assertEqual(stats.bytes_copied, 72)
        self.assertEqual(stats.submits, 1)
        np.testing.assert_allclose(self._read(out), x * 2.0, atol=1e-6)
        got_final = self._read(final)
        np.testing.assert_allclose(got_final[4:6], x[2:4] * 2.0, atol=1e-6)
        np.testing.assert_array_equal(got_final[:4], np.zeros(4, dtype=np.float32))

    def test_two_flushes_accumulate_two_submits(self):
        x = np.ones(16, dtype=np.float32)
        src = self._buf(data=x)
        tmp = self._buf()
        out = self._buf()
        batch = cb.CommandBatch(self.device)
        batch.dispatch(self.double_pipe, self._bind(self.double_pipe, src, tmp), (1, 1, 1))
        self.assertTrue(batch.flush())
        batch.dispatch(self.plus_pipe, self._bind(self.plus_pipe, tmp, out), (1, 1, 1))
        self.assertTrue(batch.flush())
        self.assertEqual(batch.stats.submits, 2)
        self.assertEqual(batch.stats.dispatches, 2)
        np.testing.assert_allclose(self._read(out), np.full(16, 3.0), atol=1e-6)

    def test_cancel_drops_pending_commands_without_submit(self):
        x = np.arange(16, dtype=np.float32)
        src = self._buf(data=x)
        dst = self._buf()
        batch = cb.CommandBatch(self.device)
        batch.dispatch(self.double_pipe, self._bind(self.double_pipe, src, dst), (1, 1, 1))
        self.assertEqual(batch.pending, 1)
        batch.cancel()
        self.assertEqual(batch.pending, 0)
        self.assertEqual(batch.stats.submits, 0)
        # After cancel the batch encodes a fresh command stream.
        batch.dispatch(self.double_pipe, self._bind(self.double_pipe, src, dst), (1, 1, 1))
        self.assertTrue(batch.flush())
        np.testing.assert_allclose(self._read(dst), x * 2.0, atol=1e-6)

    def test_context_manager_flushes_pending_work(self):
        x = np.arange(16, dtype=np.float32)
        src = self._buf(data=x)
        dst = self._buf()
        proxy = _ProxyDevice(self.device)
        with cb.CommandBatch(proxy) as batch:
            batch.dispatch(self.double_pipe, self._bind(self.double_pipe, src, dst), (1, 1, 1))
        self.assertTrue(batch.closed)
        self.assertEqual(batch.stats.submits, 1)
        self.assertEqual(len(proxy.queue.submit_calls), 1)
        np.testing.assert_allclose(self._read(dst), x * 2.0, atol=1e-6)

    def test_context_manager_does_not_submit_on_exception(self):
        x = np.ones(16, dtype=np.float32)
        src = self._buf(data=x)
        dst = self._buf()
        proxy = _ProxyDevice(self.device)
        with self.assertRaises(RuntimeError):
            with cb.CommandBatch(proxy) as batch:
                batch.dispatch(self.double_pipe, self._bind(self.double_pipe, src, dst), (1, 1, 1))
                raise RuntimeError("abort layer")
        self.assertTrue(batch.closed)
        self.assertEqual(batch.stats.submits, 0)
        self.assertEqual(len(proxy.queue.submit_calls), 0)


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cb.main()
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS3-071-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-071-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
