"""Tests for tests/bench_gguf_open.py (ATLAS-055).

    python tests/test_bench_gguf_open.py   ->  ATLAS_055_BENCH_TESTS PASS
"""
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parent / "bench_gguf_open.py"
_spec = importlib.util.spec_from_file_location("bench_gguf_open_under_test", str(BENCH))
b = importlib.util.module_from_spec(_spec)
sys.modules["bench_gguf_open_under_test"] = b
_spec.loader.exec_module(b)


def mini_gguf(version=3, tensors=1, align_kv=True):
    """Tiny valid GGUF with `tensors` F32 tensors of shape [4]."""
    ln = (lambda n: struct.pack("<I", n)) if version == 2 else (lambda n: struct.pack("<Q", n))

    def s(v):
        raw = v.encode()
        return ln(len(raw)) + raw

    out = bytearray(b"GGUF" + struct.pack("<I", version) + ln(tensors) + ln(2 if align_kv else 1))
    out += s("general.architecture") + struct.pack("<I", 8) + s("llama")
    if align_kv:
        out += s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)
    for i in range(tensors):
        out += s(f"t{i}") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<IQ", 0, i * 32)
    while len(out) % 32:
        out += b"\0"
    out += b"\0" * (32 * tensors)
    return bytes(out)


class ParserTests(unittest.TestCase):
    def test_golden_fixture_parses_to_the_known_shape(self):
        info = b.open_partial(str(b.GOLDEN))
        self.assertEqual(info["version"], 3)
        self.assertEqual(info["tensor_count"], 21)
        self.assertEqual(info["alignment"], 32)
        self.assertEqual(info["data_start"] % 32, 0)
        self.assertLess(info["header_bytes"], 4096)
        self.assertEqual(info["metadata"]["general.architecture"], "llama")
        self.assertIn("model.embed_tokens.weight", [t["name"] for t in info["tensors"]])

    def test_v3_and_v2_layouts(self):
        for version in (2, 3):
            info = b.read_gguf_open(mini_gguf(version, tensors=3))
            self.assertEqual((info["version"], info["tensor_count"]), (version, 3))
            self.assertEqual([t["name"] for t in info["tensors"]], ["t0", "t1", "t2"])
            self.assertEqual(info["data_start"] % 32, 0)

    def test_default_alignment_when_key_missing(self):
        info = b.read_gguf_open(mini_gguf(3, align_kv=False))
        self.assertEqual(info["alignment"], 32)

    def test_bad_inputs_raise_value_error(self):
        good = mini_gguf()
        with self.assertRaisesRegex(ValueError, "bad magic"):
            b.read_gguf_open(b"XXXX" + good[4:])
        with self.assertRaisesRegex(ValueError, "unsupported GGUF version"):
            b.read_gguf_open(good[:4] + struct.pack("<I", 9) + good[8:])
        with self.assertRaisesRegex(ValueError, "truncated"):
            b.read_gguf_open(good[:30])
        with self.assertRaisesRegex(ValueError, "shorter than 8"):
            b.read_gguf_open(b"GG")
        huge = good[:8] + struct.pack("<QQ", 10_000_000, 0)
        with self.assertRaisesRegex(ValueError, "sanity limit"):
            b.read_gguf_open(huge)

    def test_synthetic_builder_makes_a_valid_large_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.gguf"
            meta = b.build_synthetic(p, 4)
            self.assertEqual(os.path.getsize(p), meta["bytes"])
            self.assertGreater(meta["bytes"], 3 * b.MB)
            info = b.open_partial(str(p))
            self.assertEqual((info["tensor_count"], info["kv_count"]), (4, 3))
            nbytes = (meta["bytes"] - info["data_start"]) // 4
            for i, t in enumerate(info["tensors"]):
                self.assertEqual(t["offset"], i * nbytes)
                self.assertLessEqual(info["data_start"] + t["offset"] + t["dims"][0] * t["dims"][1] * 4, meta["bytes"])
            full = b.read_gguf_open(Path(p).read_bytes())
            self.assertEqual(len(full["metadata"]["tokenizer.ggml.tokens"]), 32000)
            self.assertEqual(full["metadata"]["tokenizer.ggml.tokens"][31999], "tok_31999")


class StatsTests(unittest.TestCase):
    def test_summarize_known_values(self):
        s = b.summarize([5.0, 1.0, 3.0, 2.0, 4.0])
        self.assertEqual((s["n"], s["min_ms"], s["median_ms"], s["max_ms"]), (5, 1.0, 3.0, 5.0))
        self.assertEqual(s["mean_ms"], 3.0)
        self.assertEqual(s["p95_ms"], 5.0)

    def test_summarize_single_and_empty(self):
        self.assertEqual(b.summarize([2.5])["p95_ms"], 2.5)
        with self.assertRaises(ValueError):
            b.summarize([])

    def test_time_op_measures_real_elapsed_time(self):
        import time
        samples = b.time_op(lambda: time.sleep(0.02), 3)
        self.assertEqual(len(samples), 3)
        self.assertTrue(all(18.0 <= s < 500.0 for s in samples), samples)


def good_report():
    lat = {"n": 3, "min_ms": 1, "median_ms": 2, "p95_ms": 3, "mean_ms": 2, "max_ms": 3}
    mem = {"measured": True, "resident_delta_mb": 1.0}
    modes = {"partial": {"latency": lat, "memory": dict(mem)}, "full": {"latency": lat, "memory": dict(mem)},
             "rust": {"latency": None, "memory": None, "unavailable_reason": "dll missing"}}
    return {"cases": [{"label": "big", "file_bytes": 100 * b.MB, "file_mb": 100.0, "modes": modes}]}


class HonestyTests(unittest.TestCase):
    def test_good_report_passes(self):
        self.assertEqual(b.check_report(good_report()), [])

    def test_null_native_without_reason_is_rejected(self):
        r = good_report()
        del r["cases"][0]["modes"]["rust"]["unavailable_reason"]
        self.assertTrue(any("null without a reason" in p for p in b.check_report(r)))

    def test_missing_or_unmeasured_modes_are_rejected(self):
        r = good_report()
        r["cases"][0]["modes"]["full"]["memory"]["measured"] = False
        self.assertTrue(any("full: missing measurement" in p for p in b.check_report(r)))
        r2 = good_report()
        del r2["cases"][0]["modes"]["partial"]
        self.assertTrue(any("partial: missing measurement" in p for p in b.check_report(r2)))

    def test_non_positive_latency_is_rejected(self):
        r = good_report()
        r["cases"][0]["modes"]["partial"]["latency"]["median_ms"] = 0
        self.assertTrue(any("non-positive latency" in p for p in b.check_report(r)))

    def test_partial_that_touches_most_of_the_file_is_rejected(self):
        r = good_report()
        r["cases"][0]["modes"]["partial"]["memory"]["resident_delta_mb"] = 80.0
        self.assertTrue(any("touched 80.0 MB of 100.0 MB" in p for p in b.check_report(r)))


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = Path(tempfile.mkdtemp(prefix="atlas055_t_")) / "report.json"
        cls.proc = subprocess.run([sys.executable, str(BENCH), "--quick", "--out", str(out)],
                                  capture_output=True, text=True, timeout=600)
        cls.report = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None

    def test_quick_run_exits_zero_with_pass_token(self):
        self.assertEqual(self.proc.returncode, 0, self.proc.stderr[-800:])
        self.assertIn(b.PASS_TOKEN, self.proc.stdout)
        self.assertEqual(self.report["problems"], [])

    def test_report_has_both_cases_and_declares_units_and_cache(self):
        self.assertEqual([c["label"] for c in self.report["cases"]], ["golden_f32", "synthetic"])
        self.assertEqual(self.report["units"]["latency"], "ms")
        self.assertIn("MB", self.report["units"]["memory"])
        for c in self.report["cases"]:
            self.assertIn("warm", c["cache"])

    def test_full_read_costs_about_the_file_size_and_partial_costs_far_less(self):
        syn = next(c for c in self.report["cases"] if c["label"] == "synthetic")
        full = syn["modes"]["full"]["memory"]["resident_delta_mb"]
        part = syn["modes"]["partial"]["memory"]["resident_delta_mb"]
        self.assertGreater(full, 0.9 * syn["file_mb"], f"full read held {full} MB of a {syn['file_mb']} MB file")
        self.assertLess(part, 0.5 * syn["file_mb"])
        self.assertLess(part, full)
        self.assertEqual(syn["modes"]["partial"]["memory"]["taken_while"], "file still open/held")

    def test_latencies_are_real_positive_numbers_and_ordered(self):
        for c in self.report["cases"]:
            for mode in ("partial", "full"):
                lat = c["modes"][mode]["latency"]
                self.assertGreater(lat["min_ms"], 0)
                self.assertLessEqual(lat["min_ms"], lat["median_ms"])
                self.assertLessEqual(lat["median_ms"], lat["max_ms"])
                self.assertEqual(lat["n"], 5)

    def test_native_is_measured_or_explained_never_invented(self):
        for c in self.report["cases"]:
            rust = c["modes"]["rust"]
            if rust["latency"] is None:
                self.assertTrue(rust["unavailable_reason"])
                self.assertIsNone(rust["memory"])
            else:
                self.assertGreater(rust["latency"]["median_ms"], 0)

    def test_header_bytes_is_tiny_compared_with_the_synthetic_file(self):
        syn = next(c for c in self.report["cases"] if c["label"] == "synthetic")
        self.assertLess(syn["header_bytes"], 0.1 * syn["file_bytes"])
        self.assertEqual(syn["tensor_count"], 4)


class ChildTests(unittest.TestCase):
    def test_child_protocol_returns_before_after_and_time(self):
        proc = subprocess.run([sys.executable, str(BENCH), "--child", "partial", str(b.GOLDEN)],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        d = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertTrue(d["available"])
        self.assertGreater(d["before_bytes"], 1_000_000)
        self.assertGreaterEqual(d["after_bytes"], 0)
        self.assertEqual(d["kept"], 21)
        self.assertGreater(d["open_ms"], 0)


if __name__ == "__main__":
    result = unittest.main(verbosity=2, exit=False).result
    if result.wasSuccessful() and result.testsRun >= 20:
        print("ATLAS_055_BENCH_TESTS PASS")
        sys.exit(0)
    sys.exit(1)
