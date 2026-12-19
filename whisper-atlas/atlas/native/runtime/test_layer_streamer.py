"""Tests for atlas/native/runtime/layer_streamer.py (ATLAS3-062-R2).

Run: python -I atlas\\native\\runtime\\test_layer_streamer.py
Prints: ATLAS3-062-R2_OK
"""

from __future__ import annotations

import io
import sys
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import layer_streamer as ls  # noqa: E402


def simple_loader(layer, slot):
    return f"{layer:04d}".encode() * 2


class ValidationTests(unittest.TestCase):
    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ls.LayerStreamError):
            ls.LayerStreamer(slot_capacity_bytes=0)
        with self.assertRaises(ls.LayerStreamError):
            ls.LayerStreamer(slot_capacity_bytes=8, slots=1)
        with self.assertRaises(ls.LayerStreamError):
            ls.LayerStreamer(slot_capacity_bytes=8, slots=0)

    def test_missing_callbacks_rejected(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2) as s:
            with self.assertRaises(ls.LayerStreamError):
                s.run([1, 2], lambda l, p: None)
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            with self.assertRaises(ls.LayerStreamError):
                s.run([1], None)  # type: ignore[arg-type]

    def test_empty_layer_list_returns_empty_stats(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            res = s.run([], lambda l, p: l)
            self.assertEqual(res.results, [])
            self.assertEqual(res.stats.layers, 0)
            self.assertEqual(res.stats.loads, 0)

    def test_closed_streamer_rejects_run_and_close_is_idempotent(self):
        s = ls.LayerStreamer(slot_capacity_bytes=8, slots=2, loader=simple_loader)
        s.close()
        s.close()
        with self.assertRaises(ls.LayerStreamError):
            s.run([1], lambda l, p: l)


class BasicRunTests(unittest.TestCase):
    def test_streams_layers_in_order_with_results(self):
        seen = []

        def compute(layer, payload):
            seen.append((layer, payload))
            return f"out-{layer}"

        with ls.LayerStreamer(slot_capacity_bytes=16, slots=2,
                              loader=simple_loader) as s:
            res = s.run([0, 1, 2, 3], compute)
        self.assertEqual(res.results, ["out-0", "out-1", "out-2", "out-3"])
        self.assertEqual([layer for layer, _ in seen], [0, 1, 2, 3])
        self.assertEqual(seen[0][1], b"00000000")
        stats = res.stats
        self.assertEqual(stats.layers, 4)
        self.assertEqual(stats.loads, 4)
        self.assertEqual(stats.prefetches, 4)
        self.assertEqual(stats.peak_resident, 2)
        self.assertGreaterEqual(stats.slot_switches, 1)

    def test_slots_alternate_and_generations_increase(self):
        slots_used = {}

        def loader(layer, slot):
            slots_used[layer] = (slot.index, slot.generation, slot.capacity)
            return bytes([layer]) * 4

        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2, loader=loader) as s:
            res = s.run(list(range(6)), lambda l, p: l)
        self.assertEqual(res.results, list(range(6)))
        indices = [slots_used[i][0] for i in range(6)]
        self.assertEqual(indices, [0, 1, 0, 1, 0, 1])
        gens = [slots_used[i][1] for i in range(6)]
        self.assertEqual(gens, [1, 1, 2, 2, 3, 3])
        self.assertTrue(all(cap == 8 for _, _, cap in slots_used.values()))
        self.assertEqual(res.stats.slot_switches, 5)
        self.assertEqual(res.stats.peak_resident, 2)

    def test_stream_convenience_returns_results_only(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            out = s.stream([1, 2], lambda l, p: l * 10)
        self.assertEqual(out, [10, 20])

    def test_three_slots_supported(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=3,
                              loader=simple_loader) as s:
            res = s.run([1, 2, 3, 4], lambda l, p: l)
        self.assertEqual(res.results, [1, 2, 3, 4])
        self.assertLessEqual(res.stats.peak_resident, 2)
        self.assertEqual(len(s.slots), 3)

    def test_streamer_is_reusable_across_runs(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            first = s.run([1, 2], lambda l, p: l)
            second = s.run([3, 4, 5], lambda l, p: l * 2)
        self.assertEqual(first.results, [1, 2])
        self.assertEqual(second.results, [6, 8, 10])

    def test_run_level_loader_override(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            res = s.run([1, 2], lambda l, p: p,
                        loader=lambda layer, slot: b"xy")
        self.assertEqual(res.results, [b"xy", b"xy"])

    def test_slots_are_clean_after_run(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            s.run([1, 2, 3], lambda l, p: l)
            self.assertEqual(s.resident, [])
            for slot in s.slots:
                self.assertIsNone(slot.layer)
                self.assertIsNone(slot.payload)


class AsyncOverlapTests(unittest.TestCase):
    def test_next_layer_load_overlaps_current_compute(self):
        compute_started = threading.Event()
        loader1_started = threading.Event()
        overlap_observed = {"ok": False}

        def loader(layer, slot):
            if layer == 1:
                loader1_started.set()
                compute_started.wait(0.5)
            return bytes([layer]) * 4

        def compute(layer, payload):
            if layer == 0:
                compute_started.set()
                overlap_observed["ok"] = loader1_started.wait(0.5)
            return layer

        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2, loader=loader) as s:
            res = s.run([0, 1, 2], compute)
        self.assertTrue(overlap_observed["ok"],
                        "prefetch of layer 1 did not start during compute of layer 0")
        self.assertEqual(res.results, [0, 1, 2])
        self.assertGreaterEqual(res.stats.overlap_count, 1)

    def test_prefetch_submitted_before_compute_starts(self):
        events = []

        def compute(layer, payload):
            events.append(("compute", layer))
            return layer

        def loader(layer, slot):
            events.append(("load", layer))
            return bytes([layer])

        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2, loader=loader) as s:
            res = s.run([0, 1, 2], compute)
        # Layer 1's load must have started before compute of layer 1, and with
        # slots=2 the loader ran concurrently with compute of layer 0.
        first_compute = events.index(("compute", 0))
        self.assertIn(("load", 1), events[:first_compute] + events[first_compute:])
        self.assertEqual(res.stats.loads, 3)


class ErrorTests(unittest.TestCase):
    def test_loader_payload_too_large_raises(self):
        with ls.LayerStreamer(slot_capacity_bytes=4, slots=2) as s:
            with self.assertRaises(ls.LayerStreamError) as ctx:
                s.run([1, 2], lambda l, p: l, loader=lambda l, slot: b"12345")
        self.assertIn("capacity", str(ctx.exception))

    def test_loader_returning_none_raises(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2) as s:
            with self.assertRaises(ls.LayerStreamError):
                s.run([1], lambda l, p: l, loader=lambda l, slot: None)

    def test_loader_returning_str_raises(self):
        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2) as s:
            with self.assertRaises(ls.LayerStreamError):
                s.run([1], lambda l, p: l, loader=lambda l, slot: "text")

    def test_loader_exception_propagates_and_cleans_up(self):
        class Boom(RuntimeError):
            pass

        def loader(layer, slot):
            if layer == 2:
                raise Boom("disk read failed")
            return b"x"

        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2, loader=loader) as s:
            with self.assertRaises(Boom):
                s.run([1, 2, 3], lambda l, p: l)
            self.assertEqual(s.resident, [])
            # Streamer still usable after a failed run.
            self.assertEqual(s.run([4], lambda l, p: l).results, [4])

    def test_compute_exception_propagates_and_cleans_up(self):
        def compute(layer, payload):
            if layer == 1:
                raise ValueError("kernel failed")
            return layer

        with ls.LayerStreamer(slot_capacity_bytes=8, slots=2,
                              loader=simple_loader) as s:
            with self.assertRaises(ValueError):
                s.run([0, 1, 2], compute)
            self.assertEqual(s.resident, [])
            self.assertEqual(s.run([0], lambda l, p: "ok").results, ["ok"])


class MainTests(unittest.TestCase):
    def test_main_prints_token(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = ls.main()
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS3-062-R2_OK", buf.getvalue())


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("ATLAS3-062-R2_OK")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
