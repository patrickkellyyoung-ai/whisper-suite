"""Tests for ATLAS-064 SafetensorsTensorSource (single-file safetensors, zero-copy)."""
import contextlib
import gc
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.errors import InvalidModelError, UnsupportedDtypeError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402
from atlas.sources import safetensors_source as ss  # noqa: E402
from atlas.sources.safetensors_source import SafetensorsTensorSource  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny"
SINGLE = FIXTURES / "single_safetensors"
SHARDED = FIXTURES / "sharded_safetensors"


def build_st(tensors, metadata=None, header_override=None, trailing=b"", pad_before=b""):
    """Build real safetensors bytes. tensors: [(name, dtype, shape, raw_bytes)]."""
    header, blob, cursor = {}, b"", 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [cursor + len(pad_before), cursor + len(pad_before) + len(raw)]}
        blob += raw
        cursor += len(raw)
    if header_override is not None:
        header = header_override
    hb = json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(hb)) + hb + pad_before + blob + trailing


def independent_read(path):
    """Straight-line parse with no code shared with the module under test."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    hdr = json.loads(raw[8:8 + n])
    out = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        s, e = v["data_offsets"]
        out[k] = (v["dtype"], tuple(v["shape"]), raw[8 + n + s: 8 + n + e])
    return out


class GoldenFixtureTests(unittest.TestCase):
    def test_reads_all_21_tensors(self):
        with SafetensorsTensorSource(SINGLE) as src:
            self.assertEqual(len(src.list_tensors()), 21)
            self.assertEqual(len(src), 21)

    def test_is_a_tensor_source_with_expected_identity(self):
        with SafetensorsTensorSource(SINGLE) as src:
            self.assertIsInstance(src, TensorSource)
            self.assertEqual(src.format_name(), "safetensors")
            self.assertTrue(all(isinstance(t, TensorInfo) for t in src.list_tensors()))

    def test_accepts_file_path_or_directory(self):
        with SafetensorsTensorSource(SINGLE / "model.safetensors") as a, \
                SafetensorsTensorSource(str(SINGLE)) as b:
            self.assertEqual([t.name for t in a.list_tensors()], [t.name for t in b.list_tensors()])

    def test_every_tensor_matches_independent_parse_byte_for_byte(self):
        expected = independent_read(SINGLE / "model.safetensors")
        with SafetensorsTensorSource(SINGLE) as src:
            self.assertEqual(set(expected), {t.name for t in src.list_tensors()})
            for t in src.list_tensors():
                dtype, shape, raw = expected[t.name]
                self.assertEqual(t.dtype, dtype)
                self.assertEqual(t.shape, shape)
                self.assertEqual(t.nbytes, len(raw))
                mv = src.read_tensor_view(t.name)
                self.assertEqual(bytes(mv), raw, t.name)
                mv.release()

    def test_typed_arrays_have_right_shape_dtype_and_values(self):
        expected = independent_read(SINGLE / "model.safetensors")
        with SafetensorsTensorSource(SINGLE) as src:
            arrays = {}
            for t in src.list_tensors():
                arr = src.read_tensor_array(t.name)
                arrays[t.name] = arr
                self.assertEqual(arr.shape, t.shape)
                self.assertEqual(arr.dtype, np.dtype("<f4"))
                ref = np.frombuffer(expected[t.name][2], dtype="<f4").reshape(t.shape)
                np.testing.assert_array_equal(arr, ref)
            self.assertTrue(np.isfinite(arrays["lm_head.weight"]).all())
            arrays.clear()
            del arr
            gc.collect()

    def test_zero_bytes_copied_by_address(self):
        with SafetensorsTensorSource(SINGLE) as src:
            rep = src.verify_zero_copy()
        self.assertEqual(rep["tensors"], 21)
        self.assertEqual(rep["bytes_copied"], 0)
        self.assertEqual(rep["bytes_served"], 427264)

    def test_measurement_is_not_vacuous_a_copying_reader_is_caught(self):
        """Negative control: if views were copies, verify_zero_copy must say so."""
        with SafetensorsTensorSource(SINGLE) as src:
            real = src.read_tensor_view

            def copying(name):
                mv = real(name)
                dup = bytes(mv)
                mv.release()
                return memoryview(dup)

            with mock.patch.object(src, "read_tensor_view", copying):
                rep = src.verify_zero_copy()
        self.assertEqual(rep["bytes_copied"], rep["bytes_served"])
        self.assertGreater(rep["bytes_copied"], 0)

    def test_reading_every_tensor_allocates_far_less_than_the_file(self):
        with SafetensorsTensorSource(SINGLE) as src:
            names = [t.name for t in src.list_tensors()]
            total = sum(t.nbytes for t in src.list_tensors())
            tracemalloc.start()
            try:
                before = tracemalloc.take_snapshot()
                views = [src.read_tensor_view(n) for n in names]
                arrays = [src.read_tensor_array(n) for n in names]
                peak = tracemalloc.get_traced_memory()[1]
                after = tracemalloc.take_snapshot()
            finally:
                tracemalloc.stop()
            self.assertLess(peak, total // 4, f"peak {peak} vs payload {total}")
            grown = sum(s.size_diff for s in after.compare_to(before, "filename") if s.size_diff > 0)
            self.assertLess(grown, total // 4)
            for v in views:
                v.release()
            del arrays
            gc.collect()

    def test_views_are_slices_of_the_mapping_and_read_only(self):
        with SafetensorsTensorSource(SINGLE) as src:
            mv = src.read_tensor_view("lm_head.weight")
            self.assertTrue(mv.readonly)
            self.assertIs(mv.obj, src._mmap)
            with self.assertRaises(TypeError):
                mv[0:1] = b"\x00"
            arr = src.read_tensor_array("lm_head.weight")
            self.assertFalse(arr.flags.writeable)
            with self.assertRaises(ValueError):
                arr[0, 0] = 1.0
            mv.release()
            del arr
            gc.collect()

    def test_metadata_carries_sibling_config(self):
        with SafetensorsTensorSource(SINGLE) as src:
            m = src.metadata()
        cfg = json.loads((SINGLE / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(m["config"], cfg)
        self.assertEqual(m["architecture"], "LlamaForCausalLM")
        self.assertEqual(m["tensor_count"], 21)
        self.assertEqual(m["format"], "safetensors")
        self.assertTrue(m["config_path"].endswith("config.json"))

    def test_metadata_is_a_copy(self):
        with SafetensorsTensorSource(SINGLE) as src:
            src.metadata()["config"]["hidden_size"] = -1
            self.assertEqual(src.metadata()["config"]["hidden_size"], 64)

    def test_unknown_tensor_raises_keyerror(self):
        with SafetensorsTensorSource(SINGLE) as src:
            with self.assertRaises(KeyError):
                src.read_tensor_view("nope")
            with self.assertRaises(KeyError):
                src.read_tensor_array("nope")
            self.assertNotIn("nope", src)
            self.assertIn("lm_head.weight", src)

    def test_tensor_offsets_are_absolute_file_offsets(self):
        raw = (SINGLE / "model.safetensors").read_bytes()
        with SafetensorsTensorSource(SINGLE) as src:
            t = src.tensor_info("model.embed_tokens.weight")
            mv = src.read_tensor_view(t.name)
            self.assertEqual(raw[t.offset: t.offset + t.nbytes], bytes(mv))
            mv.release()
            self.assertEqual(t.shard_path, str(SINGLE / "model.safetensors"))

    def test_sharded_directory_is_refused_with_a_pointer_to_the_right_loader(self):
        with self.assertRaises(InvalidModelError) as cm:
            SafetensorsTensorSource(SHARDED)
        self.assertIn("sharded", cm.exception.cause.lower())

    def test_cli_main_prints_pass_token(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ss.main([])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("bytes copied : 0", out)
        self.assertIn(ss.PASS_TOKEN, out)


class SyntheticFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="atlas064_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, data, name="model.safetensors"):
        p = os.path.join(self.tmp, name)
        Path(p).write_bytes(data)
        return p

    def test_all_supported_dtypes_round_trip(self):
        f32 = np.arange(6, dtype="<f4").reshape(2, 3)
        f16 = np.array([1.5, -2.0], dtype="<f2")
        i8 = np.array([-128, 0, 127], dtype="<i1")
        i64 = np.array([2 ** 40], dtype="<i8")
        u8 = np.array([0, 255], dtype="<u1")
        bf16_bits = np.array([0x3F80, 0xC000], dtype="<u2")  # 1.0, -2.0
        boo = np.array([True, False], dtype="?")
        p = self.write(build_st([
            ("a", "F32", (2, 3), f32.tobytes()), ("b", "F16", (2,), f16.tobytes()),
            ("c", "I8", (3,), i8.tobytes()), ("d", "I64", (1,), i64.tobytes()),
            ("e", "U8", (2,), u8.tobytes()), ("f", "BF16", (2,), bf16_bits.tobytes()),
            ("g", "BOOL", (2,), boo.tobytes())], metadata={"format": "pt"}))
        with SafetensorsTensorSource(p) as src:
            got = {n: src.read_tensor_array(n) for n in "abcdefg"}
            np.testing.assert_array_equal(got["a"], f32)
            np.testing.assert_array_equal(got["b"], f16)
            np.testing.assert_array_equal(got["c"], i8)
            np.testing.assert_array_equal(got["d"], i64)
            np.testing.assert_array_equal(got["e"], u8)
            np.testing.assert_array_equal(got["f"], bf16_bits)
            np.testing.assert_array_equal(got["g"], boo)
            self.assertEqual(src.metadata()["header_metadata"], {"format": "pt"})
            self.assertEqual(src.verify_zero_copy()["bytes_copied"], 0)
            got.clear()
            gc.collect()

    def test_scalar_and_empty_tensors(self):
        p = self.write(build_st([("s", "F32", (), np.float32(3.5).tobytes()),
                                 ("z", "F32", (0, 4), b""),
                                 ("t", "F32", (1,), np.float32(7).tobytes())]))
        with SafetensorsTensorSource(p) as src:
            s = src.read_tensor_array("s")
            z = src.read_tensor_array("z")
            self.assertEqual(s.shape, ())
            self.assertEqual(float(s), 3.5)
            self.assertEqual(z.shape, (0, 4))
            self.assertEqual(z.size, 0)
            self.assertEqual(float(src.read_tensor_array("t")[0]), 7.0)
            del s, z
            gc.collect()

    def test_missing_config_is_not_an_error(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        with SafetensorsTensorSource(p) as src:
            m = src.metadata()
        self.assertIsNone(m["config"])
        self.assertIsNone(m["config_path"])
        self.assertIsNone(m["architecture"])

    def test_architecture_falls_back_to_model_type(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        self.write(json.dumps({"model_type": "qwen2"}).encode(), "config.json")
        with SafetensorsTensorSource(p) as src:
            self.assertEqual(src.metadata()["architecture"], "qwen2")

    def _expect_invalid(self, data, needle):
        p = self.write(data)
        with self.assertRaises(InvalidModelError) as cm:
            SafetensorsTensorSource(p)
        self.assertIn(needle, cm.exception.cause)
        # constructor must not leak the mapping: the file has to be deletable (Windows locks it otherwise)
        os.remove(p)

    def test_zero_length_file(self):
        self._expect_invalid(b"", "cannot map")

    def test_shorter_than_length_prefix(self):
        self._expect_invalid(b"\x01\x02", "shorter than")

    def test_header_length_past_eof(self):
        self._expect_invalid(struct.pack("<Q", 10_000) + b"{}", "past end of file")

    def test_header_length_over_limit(self):
        self._expect_invalid(struct.pack("<Q", ss.MAX_HEADER_BYTES + 1) + b"{}", "exceeds")

    def test_header_not_json(self):
        junk = b"not json"
        self._expect_invalid(struct.pack("<Q", len(junk)) + junk, "malformed JSON header")

    def test_header_not_utf8(self):
        junk = b"\xff\xfe\xfd"
        self._expect_invalid(struct.pack("<Q", len(junk)) + junk, "malformed JSON header")

    def test_header_not_object(self):
        h = b"[1,2]"
        self._expect_invalid(struct.pack("<Q", len(h)) + h, "not a JSON object")

    def test_truncated_tensor_data(self):
        data = build_st([("a", "F32", (4,), b"\x00" * 16)])
        self._expect_invalid(data[:-4], "past the")

    def test_overlapping_tensors(self):
        hdr = {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
               "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}
        self._expect_invalid(build_st([("x", "F32", (3,), b"\x00" * 12)], header_override=hdr), "overlaps")

    def test_gap_between_tensors(self):
        hdr = {"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
               "b": {"dtype": "F32", "shape": [1], "data_offsets": [8, 12]}}
        self._expect_invalid(build_st([("x", "F32", (3,), b"\x00" * 12)], header_override=hdr), "unreferenced")

    def test_trailing_bytes_rejected(self):
        self._expect_invalid(build_st([("a", "F32", (1,), b"\x00" * 4)], trailing=b"JUNK"), "trailing")

    def test_leading_unreferenced_bytes_rejected(self):
        self._expect_invalid(build_st([("a", "F32", (1,), b"\x00" * 4)], pad_before=b"\x00" * 8),
                             "unreferenced")

    def test_size_does_not_match_shape(self):
        hdr = {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 8]}}
        self._expect_invalid(build_st([("x", "F32", (2,), b"\x00" * 8)], header_override=hdr), "needs 16")

    def test_end_before_start(self):
        hdr = {"a": {"dtype": "F32", "shape": [0], "data_offsets": [8, 4]}}
        self._expect_invalid(build_st([("x", "F32", (2,), b"\x00" * 8)], header_override=hdr), "spans")

    def test_negative_or_bool_shape_and_offsets(self):
        for shape in ([-1], [True], ["2"], 3):
            hdr = {"a": {"dtype": "F32", "shape": shape, "data_offsets": [0, 4]}}
            self._expect_invalid(build_st([("x", "F32", (1,), b"\x00" * 4)], header_override=hdr),
                                 "invalid shape")
        for offs in ([0], [0, 4, 8], [-1, 3], [0, True], "0:4"):
            hdr = {"a": {"dtype": "F32", "shape": [1], "data_offsets": offs}}
            self._expect_invalid(build_st([("x", "F32", (1,), b"\x00" * 4)], header_override=hdr),
                                 "invalid data_offsets")

    def test_tensor_entry_not_object(self):
        self._expect_invalid(build_st([("x", "F32", (1,), b"\x00" * 4)], header_override={"a": 5}),
                             "not an object")

    def test_metadata_not_object(self):
        hdr = {"__metadata__": "oops", "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
        self._expect_invalid(build_st([("x", "F32", (1,), b"\x00" * 4)], header_override=hdr),
                             "__metadata__")

    def test_unknown_dtype_is_unsupported_dtype_error(self):
        p = self.write(build_st([("a", "F8_E4M3", (4,), b"\x00" * 4)]))
        with self.assertRaises(UnsupportedDtypeError) as cm:
            SafetensorsTensorSource(p)
        self.assertEqual(cm.exception.code, "UNSUPPORTED_DTYPE")
        self.assertIn("F8_E4M3", cm.exception.cause)
        os.remove(p)

    def test_malformed_sibling_config_fails_and_releases_file(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        self.write(b"{not json", "config.json")
        with self.assertRaises(InvalidModelError) as cm:
            SafetensorsTensorSource(p)
        self.assertIn("config.json", cm.exception.cause)
        os.remove(p)

    def test_sibling_config_must_be_object(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        self.write(b"[1]", "config.json")
        with self.assertRaises(InvalidModelError):
            SafetensorsTensorSource(p)

    def test_missing_path_and_empty_directory(self):
        with self.assertRaises(InvalidModelError):
            SafetensorsTensorSource(os.path.join(self.tmp, "ghost.safetensors"))
        with self.assertRaises(InvalidModelError) as cm:
            SafetensorsTensorSource(self.tmp)
        self.assertIn("no model.safetensors", cm.exception.cause)

    def test_use_after_close_and_idempotent_close(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        src = SafetensorsTensorSource(p)
        src.close()
        src.close()
        self.assertTrue(src.closed)
        for call in (src.list_tensors, lambda: src.read_tensor_view("a"),
                     lambda: src.read_tensor_array("a"), src.verify_zero_copy):
            with self.assertRaises(ValueError):
                call()
        os.remove(p)  # mapping and handle really are gone

    def test_close_with_live_view_fails_loudly_then_recovers(self):
        p = self.write(build_st([("a", "F32", (1,), b"\x00" * 4)]))
        src = SafetensorsTensorSource(p)
        mv = src.read_tensor_view("a")
        with self.assertRaises(BufferError):
            src.close()
        self.assertTrue(src.closed)  # no further reads possible on a half-closed source
        with self.assertRaises(ValueError):
            src.read_tensor_view("a")
        mv.release()
        del mv
        gc.collect()
        src.close()  # idempotent after a failed close

    def test_dir_with_only_index_names_sharded_loader(self):
        self.write(b"{}", "model.safetensors.index.json")
        with self.assertRaises(InvalidModelError) as cm:
            SafetensorsTensorSource(self.tmp)
        self.assertIn("ShardedSafetensorsSource", cm.exception.cause)


if __name__ == "__main__":
    unittest.main()
