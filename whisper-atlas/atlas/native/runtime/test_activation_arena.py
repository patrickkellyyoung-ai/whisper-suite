"""Tests for atlas/native/runtime/activation_arena.py (ATLAS3-055-R2).

Covers the pure planner (alignment, slot sizes, validation) and runs the real
persistent GPU arena on the WebGPU adapter: write/read roundtrips, slot
isolation, zero allocations across repeated token steps, bind group entries
consumed by an actual WGSL compute shader, and close semantics.

Run:  python -I atlas\\native\\runtime\\test_activation_arena.py
Prints: ATLAS3-055-R2_OK
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import activation_arena as aa  # noqa: E402

TEST_WGSL = """
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read> params: array<u32>;

@compute @workgroup_size(16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params[0]) { return; }
    out[gid.x] = x[gid.x] * 2.0;
}
"""


def _device():
    import wgpu  # type: ignore
    adapter = wgpu.gpu.request_adapter_sync(power_preference="high-performance")
    if adapter is None:
        raise aa.ArenaError("no WebGPU adapter available")
    return adapter.request_device_sync(), wgpu


class PlanTests(unittest.TestCase):
    def test_transformer_plan_slots_and_alignment(self):
        plan = aa.build_transformer_plan(
            max_tokens=4, hidden_size=128, intermediate_size=256,
            n_heads=4, head_dim=32, n_kv_heads=2, vocab=1000, logits_tokens=2)
        expected = {"x", "residual", "norm", "q", "k", "v", "attn_out",
                    "gate", "up", "down", "logits"}
        self.assertEqual(set(plan.names()), expected)
        self.assertEqual(plan.slot("x").nbytes, 4 * 128 * 4)
        self.assertEqual(plan.slot("q").nbytes, 4 * 4 * 32 * 4)
        self.assertEqual(plan.slot("k").nbytes, 4 * 2 * 32 * 4)
        self.assertEqual(plan.slot("logits").nbytes, 2 * 1000 * 4)
        for slot in plan.slots:
            self.assertEqual(slot.offset % aa.ALIGNMENT, 0, slot)
        self.assertEqual(plan.total_bytes % aa.ALIGNMENT, 0)
        self.assertGreaterEqual(plan.total_bytes, plan.used_bytes)

    def test_vocab_zero_omits_logits(self):
        plan = aa.build_transformer_plan(
            max_tokens=1, hidden_size=8, intermediate_size=16,
            n_heads=1, head_dim=8, vocab=0)
        self.assertFalse(plan.has("logits"))
        self.assertTrue(plan.has("x"))

    def test_kv_heads_defaults_to_heads(self):
        plan = aa.build_transformer_plan(
            max_tokens=1, hidden_size=16, intermediate_size=32,
            n_heads=2, head_dim=8)
        self.assertEqual(plan.slot("k").n_floats, 2 * 8)

    def test_plan_validation_errors(self):
        base = dict(max_tokens=1, hidden_size=8, intermediate_size=16,
                    n_heads=2, head_dim=4)
        for key, bad in (("max_tokens", 0), ("hidden_size", -1), ("n_heads", 0),
                         ("n_kv_heads", 3), ("logits_tokens", 0)):
            kwargs = dict(base)
            if key == "logits_tokens":
                kwargs["vocab"] = 10
            kwargs[key] = bad
            with self.assertRaises(aa.ArenaError, msg=f"{key}={bad}"):
                aa.build_transformer_plan(**kwargs)
        with self.assertRaises(aa.ArenaError):
            aa.build_transformer_plan(**base, vocab=-5)

    def test_plan_reserve_duplicate_and_invalid(self):
        plan = aa.ArenaPlan()
        plan.reserve("a", 4)
        with self.assertRaises(aa.ArenaError):
            plan.reserve("a", 4)
        for name, n in (("", 4), ("b", 0), ("c", -2), ("d", 1.5)):
            with self.assertRaises(aa.ArenaError):
                plan.reserve(name, n)  # type: ignore[arg-type]
        plan.freeze()
        with self.assertRaises(aa.ArenaError):
            plan.reserve("late", 4)

    def test_empty_plan_has_zero_bytes(self):
        plan = aa.ArenaPlan()
        self.assertEqual(plan.total_bytes, 0)
        self.assertEqual(plan.names(), [])


class GpuArenaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.device, cls.wgpu = _device()
        except Exception as exc:
            raise unittest.SkipTest(f"no WebGPU adapter: {exc}")

    def _plan(self):
        plan = aa.ArenaPlan()
        plan.reserve("x", 16)
        plan.reserve("q", 8)
        plan.reserve("down", 16)
        return plan.freeze()

    def test_persistent_buffers_allocated_once_per_slot(self):
        plan = self._plan()
        arena = aa.ActivationArena(self.device, plan)
        try:
            self.assertEqual(arena.stats.allocations, len(plan.slots))
            self.assertEqual(arena.stats.buffer_bytes, arena.buffer_bytes)
            self.assertEqual(set(arena.buffers), {"x", "q", "down"})
            manifest = arena.snapshot_manifest()
            self.assertEqual(set(manifest), {"x", "q", "down"})
            self.assertEqual(arena.buffer_bytes % aa.ALIGNMENT, 0)
            for slot in plan.slots:
                self.assertEqual(slot.offset % aa.ALIGNMENT, 0)
        finally:
            arena.close()

    def test_write_read_roundtrip_per_dtype(self):
        arena = aa.ActivationArena(self.device, self._plan())
        try:
            x = np.arange(16, dtype=np.float32)
            arena.write("x", x)
            np.testing.assert_array_equal(arena.read("x"), x)

            ints = np.arange(16, dtype=np.int32) * -3
            arena.write("down", ints)
            np.testing.assert_array_equal(arena.read("down", dtype=np.int32), ints)

            arena.write("q", x[:8])
            np.testing.assert_allclose(arena.read("q", shape=(2, 4)), x[:8].reshape(2, 4))
        finally:
            arena.close()

    def test_slots_are_isolated(self):
        arena = aa.ActivationArena(self.device, self._plan())
        try:
            a = np.full(16, 1.5, dtype=np.float32)
            b = np.arange(16, dtype=np.float32)
            arena.write("x", a)
            arena.write("down", b)
            arena.write("q", np.ones(8, dtype=np.float32))
            np.testing.assert_array_equal(arena.read("x"), a)
            np.testing.assert_array_equal(arena.read("down"), b)
            np.testing.assert_array_equal(arena.read("q"), np.ones(8, dtype=np.float32))
        finally:
            arena.close()

    def test_zero_allocations_across_many_token_steps(self):
        plan = self._plan()
        arena = aa.ActivationArena(self.device, plan)
        try:
            initial_allocs = arena.stats.allocations
            buf = arena.buffer_for("x")
            for t in range(100):
                arena.begin_token()
                arena.write("x", np.full(16, t, dtype=np.float32))
                arena.write("down", np.full(16, -t, dtype=np.float32))
                arena.write("q", np.full(8, t * 0.5, dtype=np.float32))
                out = arena.read("down")
                self.assertEqual(out[0], -t)
            stats = arena.stats
            self.assertEqual(stats.allocations, initial_allocs)
            self.assertEqual(stats.token_steps, 100)
            self.assertIs(arena.buffer_for("x"), buf)
        finally:
            arena.close()

    def test_binding_metadata_and_entries(self):
        arena = aa.ActivationArena(self.device, self._plan())
        try:
            slot = arena.plan.slot("q")
            b = arena.binding("q")
            self.assertIs(b["buffer"], arena.buffer_for("q"))
            self.assertEqual(b["offset"], 0)
            self.assertEqual(b["size"], slot.nbytes)
            entries = arena.entries(["x", "down"], first_binding=1)
            self.assertEqual([e["binding"] for e in entries], [1, 2])
            self.assertIs(entries[1]["resource"]["buffer"], arena.buffer_for("down"))
            self.assertEqual(entries[1]["resource"]["offset"], 0)
        finally:
            arena.close()

    def test_clear_zeroes_only_requested_slot(self):
        arena = aa.ActivationArena(self.device, self._plan())
        try:
            ones = np.ones(16, dtype=np.float32)
            arena.write("x", ones)
            arena.write("down", ones * 5)
            arena.clear("x")
            np.testing.assert_array_equal(arena.read("x"), np.zeros(16, dtype=np.float32))
            np.testing.assert_array_equal(arena.read("down"), ones * 5)
        finally:
            arena.close()

    def test_validation_errors(self):
        arena = aa.ActivationArena(self.device, self._plan())
        try:
            with self.assertRaises(aa.ArenaError):
                arena.write("nope", np.zeros(4, dtype=np.float32))
            with self.assertRaises(aa.ArenaError):
                arena.write("x", np.zeros(8, dtype=np.float32))
            with self.assertRaises(aa.ArenaError):
                arena.read("q", shape=(3, 3))
            with self.assertRaises(aa.ArenaError):
                arena.write("x", np.array([object()] * 16, dtype=object))
            with self.assertRaises(aa.ArenaError):
                arena.write_raw("q", b"123")
            with self.assertRaises(aa.ArenaError):
                arena.binding("missing")
        finally:
            arena.close()

    def test_empty_plan_cannot_allocate_arena(self):
        with self.assertRaises(aa.ArenaError):
            aa.ActivationArena(self.device, aa.ArenaPlan())

    def test_close_is_idempotent_and_blocks_use(self):
        arena = aa.ActivationArena(self.device, self._plan())
        arena.close()
        arena.close()
        self.assertTrue(arena.closed)
        self.assertTrue(arena.stats.closed)
        with self.assertRaises(aa.ArenaError):
            arena.write("x", np.zeros(16, dtype=np.float32))
        with self.assertRaises(aa.ArenaError):
            arena.binding("x")

    def test_arena_usable_as_context_manager(self):
        with aa.ActivationArena(self.device, self._plan()) as arena:
            arena.write("x", np.ones(16, dtype=np.float32))
            self.assertEqual(arena.read("x")[0], 1.0)
        self.assertTrue(arena.closed)

    def test_wgsl_shader_reads_and_writes_arena_bindings(self):
        plan = aa.ArenaPlan()
        plan.reserve("x", 16)
        plan.reserve("out", 16)
        arena = aa.ActivationArena(self.device, plan.freeze())
        try:
            module = self.device.create_shader_module(code=TEST_WGSL)
            pipeline = self.device.create_compute_pipeline(
                layout="auto", compute={"module": module, "entry_point": "main"})
            params = self.device.create_buffer_with_data(
                data=np.array([16], dtype=np.uint32),
                usage=self.wgpu.BufferUsage.STORAGE)
            entries = arena.entries(["x", "out"])
            entries.append({"binding": 2, "resource": {
                "buffer": params, "offset": 0, "size": params.size}})
            bind_group = self.device.create_bind_group(
                layout=pipeline.get_bind_group_layout(0), entries=entries)
            x = np.arange(16, dtype=np.float32)
            arena.write("x", x)
            encoder = self.device.create_command_encoder()
            cpass = encoder.begin_compute_pass()
            cpass.set_pipeline(pipeline)
            cpass.set_bind_group(0, bind_group)
            cpass.dispatch_workgroups(1, 1, 1)
            cpass.end()
            self.device.queue.submit([encoder.finish()])
            out = arena.read("out")
            np.testing.assert_allclose(out, x * 2.0, atol=1e-6)
            np.testing.assert_array_equal(arena.read("x"), x)
            self.assertEqual(arena.stats.allocations, len(arena.plan.slots))
        finally:
            arena.close()


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = aa.main()
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS3-055-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-055-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
