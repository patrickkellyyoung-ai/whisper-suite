"""Tests for ATLAS-067 open_tensor_source() factory and ShardedTensorSource."""
import contextlib
import copy
import gc
import hashlib
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.errors import AtlasError, InvalidModelError  # noqa: E402
from atlas.interfaces import TensorInfo, TensorSource  # noqa: E402
from atlas.sources import factory as fac  # noqa: E402
from atlas.sources.factory import (  # noqa: E402
    ShardedTensorSource, SourceKind, detect_source_kind, inspect_source, open_tensor_source,
    resolve_source,
)
from atlas.sources.gguf_source import GgufTensorSource  # noqa: E402
from atlas.sources.safetensors_source import SafetensorsTensorSource  # noqa: E402

FX = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny"
GGUF = FX / "model_f32.gguf"
SINGLE = FX / "single_safetensors"
SHARDED = FX / "sharded_safetensors"


def build_st(tensors, metadata=None):
    header, blob, cur = {}, b"", 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, dtype, shape, raw in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [cur, cur + len(raw)]}
        blob += raw
        cur += len(raw)
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + blob


def f32(*vals):
    return np.array(vals, dtype="<f4").tobytes()


class FixtureTests(unittest.TestCase):
    def test_three_layouts_detected_and_dispatched_to_the_right_class(self):
        cases = [(GGUF, SourceKind.GGUF, GgufTensorSource),
                 (SINGLE, SourceKind.SAFETENSORS_SINGLE, SafetensorsTensorSource),
                 (SHARDED, SourceKind.SAFETENSORS_SHARDED, ShardedTensorSource)]
        for path, kind, cls in cases:
            self.assertEqual(detect_source_kind(path), kind, path)
            with open_tensor_source(path) as src:
                self.assertIs(type(src), cls)
                self.assertIsInstance(src, TensorSource)

    def test_file_paths_inside_directories_also_work(self):
        self.assertEqual(detect_source_kind(SINGLE / "model.safetensors"), SourceKind.SAFETENSORS_SINGLE)
        self.assertEqual(detect_source_kind(SHARDED / "model.safetensors.index.json"),
                         SourceKind.SAFETENSORS_SHARDED)
        self.assertEqual(detect_source_kind(str(GGUF)), SourceKind.GGUF)  # str as well as Path

    def test_same_inspection_code_gives_identical_report_on_all_three(self):
        reports = {}
        for label, path in (("gguf", GGUF), ("single", SINGLE), ("sharded", SHARDED)):
            with open_tensor_source(path) as src:
                reports[label] = inspect_source(src)
        for label, r in reports.items():
            self.assertEqual(r["tensor_count"], 21, label)
            self.assertEqual(r["total_bytes"], 427264, label)
            self.assertEqual(r["dtypes"], {"F32": 21}, label)
        self.assertEqual(reports["gguf"]["tensors"], reports["single"]["tensors"])
        self.assertEqual(reports["single"]["tensors"], reports["sharded"]["tensors"])
        self.assertEqual(len({r["fingerprint"] for r in reports.values()}), 1)
        self.assertEqual(reports["gguf"]["format"], "gguf")
        self.assertEqual(reports["sharded"]["format"], "safetensors")

    def test_report_hashes_match_an_independent_read_of_the_file(self):
        raw = (SINGLE / "model.safetensors").read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        with open_tensor_source(SHARDED) as src:
            rep = inspect_source(src)
        for name, meta in hdr.items():
            s, e = meta["data_offsets"]
            self.assertEqual(rep["tensors"][name]["sha256"],
                             hashlib.sha256(raw[8 + n + s: 8 + n + e]).hexdigest(), name)

    def test_inspection_is_pure_abc_a_third_party_source_works_too(self):
        class Memory(TensorSource):
            def __init__(self):
                self.d = {"w": b"\x00\x00\x80\x3f"}

            def format_name(self): return "memory"
            def metadata(self): return {}
            def list_tensors(self):
                return [TensorInfo("w", (1,), "F32", 0, 4, "mem")]
            def read_tensor_view(self, name): return memoryview(self.d[name])
            def close(self): pass

        rep = inspect_source(Memory())
        self.assertEqual(rep["format"], "memory")
        self.assertEqual(rep["tensors"]["w"]["sha256"], hashlib.sha256(b"\x00\x00\x80\x3f").hexdigest())

    def test_sharded_reads_copy_zero_bytes_and_shards_stay_separate(self):
        with open_tensor_source(SHARDED) as src:
            rep = src.verify_zero_copy()
            self.assertEqual(rep["tensors"], 21)
            self.assertEqual(rep["bytes_copied"], 0)
            self.assertEqual(rep["bytes_served"], 427264)
            self.assertEqual(sorted(src.opened_shards), sorted(src.shard_names))
            paths = {t.shard_path for t in src.list_tensors()}
            self.assertEqual({Path(p).name for p in paths}, set(src.shard_names))
            self.assertEqual(len(src.shard_names), 2)

    def test_sharded_is_lazy_until_a_tensor_is_needed(self):
        with ShardedTensorSource(SHARDED) as src:
            self.assertEqual(src.opened_shards, [])
            name = next(t for t, s in src._weight_map.items() if s == src.shard_names[1])
            mv = src.read_tensor_view(name)
            self.assertEqual(src.opened_shards, [src.shard_names[1]])
            self.assertTrue(mv.readonly)
            mv.release()
            src.list_tensors()
            self.assertEqual(len(src.opened_shards), 2)

    def test_sharded_typed_array_matches_single_file(self):
        with ShardedTensorSource(SHARDED) as sh, SafetensorsTensorSource(SINGLE) as one:
            for name in ("lm_head.weight", "model.embed_tokens.weight"):
                a, b = sh.read_tensor_array(name), one.read_tensor_array(name)
                np.testing.assert_array_equal(a, b)
                del a, b
            gc.collect()

    def test_sharded_metadata(self):
        with ShardedTensorSource(SHARDED) as src:
            m = src.metadata()
        self.assertEqual(m["layout"], "sharded")
        self.assertEqual(m["tensor_count"], 21)
        self.assertEqual(len(m["shards"]), 2)
        self.assertEqual(m["architecture"], "LlamaForCausalLM")
        self.assertIn("total_size", m["index_metadata"])

    def test_sharded_unknown_tensor_and_contains(self):
        with ShardedTensorSource(SHARDED) as src:
            self.assertIn("lm_head.weight", src)
            self.assertNotIn("zzz", src)
            self.assertEqual(len(src), 21)
            with self.assertRaises(KeyError):
                src.read_tensor_view("zzz")
            with self.assertRaises(KeyError):
                src.read_tensor_array("zzz")

    def test_sharded_close_semantics(self):
        src = ShardedTensorSource(SHARDED)
        mv = src.read_tensor_view("lm_head.weight")
        with self.assertRaises(BufferError):
            src.close()
        self.assertTrue(src.closed)
        with self.assertRaises(ValueError):
            src.list_tensors()
        mv.release()
        del mv
        gc.collect()
        src.close()  # idempotent
        clean = ShardedTensorSource(SHARDED)
        clean.list_tensors()
        clean.close()
        clean.close()

    def test_corrupt_fixtures_raise_atlas_errors_not_raw_exceptions(self):
        for name in ("bad_magic.gguf", "truncated.gguf", "bad_header.safetensors"):
            with self.assertRaises(AtlasError, msg=name):
                open_tensor_source(FX / "corrupt" / name)

    def test_fixture_root_with_two_ggufs_is_ambiguous(self):
        with self.assertRaises(InvalidModelError) as cm:
            resolve_source(FX)
        self.assertIn("ambiguous", cm.exception.cause)

    def test_main_prints_pass_token_and_one_fingerprint(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = fac.main([])
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn(fac.PASS_TOKEN, out)
        fps = {line.split()[-1] for line in out.splitlines() if line.split()[:1] and line.split()[0] in
               ("GGUF", "SAFETENSORS_SINGLE", "SAFETENSORS_SHARDED")}
        self.assertEqual(len(fps), 1)


class SyntheticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="atlas067_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def w(self, name, data):
        p = Path(self.tmp) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if isinstance(data, bytes) else data.encode())
        return p

    def make_sharded(self, index_name="model.safetensors.index.json", total=None, wmap_override=None):
        a, b = f32(1, 2), f32(3, 4, 5)
        self.w("s1.safetensors", build_st([("alpha", "F32", (2,), a)]))
        self.w("s2.safetensors", build_st([("beta", "F32", (3,), b)]))
        wmap = wmap_override or {"alpha": "s1.safetensors", "beta": "s2.safetensors"}
        meta = {"total_size": len(a) + len(b) if total is None else total}
        return self.w(index_name, json.dumps({"metadata": meta, "weight_map": wmap}))

    # ---- detection ignores names
    def test_extension_is_ignored_for_every_kind(self):
        gg = self.w("weights.bin", b"GGUF" + b"\x00" * 20)
        st = self.w("weights.gguf", build_st([("a", "F32", (1,), f32(1))]))  # lies about being gguf
        ix = self.make_sharded(index_name="whatever.dat")
        self.assertEqual(detect_source_kind(gg), SourceKind.GGUF)
        self.assertEqual(detect_source_kind(st), SourceKind.SAFETENSORS_SINGLE)
        self.assertEqual(detect_source_kind(ix), SourceKind.SAFETENSORS_SHARDED)
        with open_tensor_source(st) as src:
            self.assertEqual(src.format_name(), "safetensors")

    def test_directory_resolution_rules(self):
        d1 = Path(self.tmp) / "d1"
        d1.mkdir()
        (d1 / "only.gguf").write_bytes(b"GGUF" + b"\x00" * 8)
        self.assertEqual(resolve_source(d1), (SourceKind.GGUF, d1 / "only.gguf"))
        (d1 / "model.safetensors").write_bytes(build_st([("a", "F32", (1,), f32(1))]))
        self.assertEqual(detect_source_kind(d1), SourceKind.SAFETENSORS_SINGLE)  # beats a lone gguf
        (d1 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "model.safetensors"}}))
        self.assertEqual(detect_source_kind(d1), SourceKind.SAFETENSORS_SHARDED)  # index wins

    def test_unrecognised_inputs_are_invalid_model_errors(self):
        txt = self.w("notes.gguf", "this is not a model\n")
        empty = Path(self.tmp) / "empty"
        empty.mkdir()
        json_other = self.w("other.json", json.dumps({"hello": 1}))
        for bad in (txt, empty, json_other, Path(self.tmp) / "ghost", None, 42):
            with self.assertRaises(InvalidModelError, msg=repr(bad)):
                open_tensor_source(bad)

    def test_empty_file_and_garbage_header(self):
        for name, data in (("e", b""), ("g", b"\xff" * 64), ("j", struct.pack("<Q", 2) + b"[]")):
            with self.assertRaises(InvalidModelError, msg=name):
                open_tensor_source(self.w(name, data))

    # ---- sharded synthetic
    def test_sharded_round_trip_and_values(self):
        ix = self.make_sharded()
        with open_tensor_source(ix) as src:
            self.assertIsInstance(src, ShardedTensorSource)
            self.assertEqual([t.name for t in src.list_tensors()], ["alpha", "beta"])
            arr = src.read_tensor_array("beta")
            np.testing.assert_array_equal(arr, np.array([3, 4, 5], dtype="<f4"))
            del arr
            gc.collect()
            self.assertIsNone(src.metadata()["config"])
            self.assertIsNone(src.metadata()["architecture"])

    def test_missing_shard_is_structured_and_names_affected_tensors(self):
        ix = self.make_sharded()
        os.remove(Path(self.tmp) / "s2.safetensors")
        with self.assertRaises(InvalidModelError) as cm:
            open_tensor_source(ix)
        msg = cm.exception.cause
        self.assertTrue(msg.startswith("MISSING_SHARD"))
        self.assertIn("s2.safetensors", msg)
        self.assertIn("beta", msg)
        self.assertNotIn("alpha", msg)

    def test_index_header_disagreement_is_caught_when_the_shard_opens(self):
        ix = self.make_sharded(wmap_override={"alpha": "s1.safetensors", "beta": "s1.safetensors"})
        with open_tensor_source(ix) as src:  # constructing is lazy, so this succeeds
            with self.assertRaises(InvalidModelError) as cm:
                src.read_tensor_view("alpha")
        self.assertIn("disagree", cm.exception.cause)

    def test_total_size_mismatch(self):
        ix = self.make_sharded(total=999)
        with open_tensor_source(ix) as src:
            with self.assertRaises(InvalidModelError) as cm:
                src.list_tensors()
        self.assertIn("total_size=999", cm.exception.cause)

    def test_unsafe_or_malformed_weight_maps(self):
        for shard in ("../evil.safetensors", "sub/s.safetensors", "sub\\s.safetensors", "", "..", 7):
            ix = self.make_sharded(index_name="bad.dat", wmap_override={"alpha": shard})
            with self.assertRaises(InvalidModelError, msg=repr(shard)):
                ShardedTensorSource(ix)
        for doc in ({"weight_map": {}}, {"weight_map": []}, {"nothing": 1}):
            with self.assertRaises(InvalidModelError):
                ShardedTensorSource(self.w("i.json", json.dumps(doc)))
        with self.assertRaises(InvalidModelError):
            ShardedTensorSource(self.w("i2.json", "{ not json"))
        with self.assertRaises(InvalidModelError):
            ShardedTensorSource(Path(self.tmp) / "nope.json")

    def test_corrupt_shard_surfaces_on_use_and_does_not_leak_the_file(self):
        ix = self.make_sharded()
        (Path(self.tmp) / "s1.safetensors").write_bytes(b"\x01\x02")
        with open_tensor_source(ix) as src:
            with self.assertRaises(InvalidModelError):
                src.read_tensor_view("alpha")
        os.remove(Path(self.tmp) / "s1.safetensors")  # would fail on Windows if the map leaked

    def test_malformed_sibling_config_for_sharded(self):
        ix = self.make_sharded()
        self.w("config.json", "{oops")
        with self.assertRaises(InvalidModelError):
            ShardedTensorSource(ix)

    # ---- negative control
    def test_inspection_distinguishes_different_weights(self):
        a = self.w("a.safetensors", build_st([("w", "F32", (2,), f32(1, 2))]))
        b = self.w("b.safetensors", build_st([("w", "F32", (2,), f32(1, 2.5))]))
        with open_tensor_source(a) as sa, open_tensor_source(b) as sb:
            ra, rb = inspect_source(sa), inspect_source(sb)
        self.assertNotEqual(ra["fingerprint"], rb["fingerprint"])
        self.assertNotEqual(ra["tensors"]["w"]["sha256"], rb["tensors"]["w"]["sha256"])
        self.assertEqual(ra["tensors"]["w"]["shape"], rb["tensors"]["w"]["shape"])

    def test_inspection_report_is_json_serialisable_and_not_aliased(self):
        a = self.w("a.safetensors", build_st([("w", "F32", (2,), f32(1, 2))]))
        with open_tensor_source(a) as s:
            r = inspect_source(s)
        json.dumps(r)
        r2 = copy.deepcopy(r)
        r2["tensors"]["w"]["shape"].append(9)
        self.assertEqual(r["tensors"]["w"]["shape"], [2])


if __name__ == "__main__":
    unittest.main()
