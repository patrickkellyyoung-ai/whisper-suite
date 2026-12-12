"""ATLAS-078: Epic 4 end-to-end suite - GGUF, single Safetensors, sharded Safetensors, corrupt fixtures.

Everything goes through the public entry point ``open_tensor_source`` and the real
golden fixtures (read-only). Mutation cases (missing shard, bad shard, swapped index)
use tiny temp files built in the test; no weight file is copied anywhere.

Run:  python tests/test_epic4_sources.py   -> prints "ATLAS-078 PASS"
      python -m pytest tests/test_epic4_sources.py
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

WS = Path(__file__).resolve().parent.parent
if str(WS) not in sys.path:
    sys.path.insert(0, str(WS))

from atlas.errors import AtlasError, InvalidModelError  # noqa: E402
from atlas.nocopy_audit import NoCopyAudit  # noqa: E402
from atlas.sources import integrity  # noqa: E402
from atlas.sources.factory import (  # noqa: E402
    ShardedTensorSource,
    SourceKind,
    detect_source_kind,
    inspect_source,
    open_tensor_source,
)
from atlas.sources.lifetime import SourceLifetimeManager, process_handle_count  # noqa: E402
from atlas.sources.name_map import map_names, to_logical  # noqa: E402
from atlas.sources.sharded_safetensors import (  # noqa: E402
    INDEX_FILENAME,
    CorruptShardError,
    MissingShardError,
    ShardedSafetensorsSource,
)

FX = WS / "fixtures" / "golden_llama_tiny"
GGUF_F32 = FX / "model_f32.gguf"
GGUF_Q8 = FX / "model_q8_0.gguf"
ST_SINGLE = FX / "single_safetensors"
ST_SHARDED = FX / "sharded_safetensors"
CORRUPT = FX / "corrupt"


def _logical_shapes(src) -> dict[str, tuple[int, ...]]:
    names = {t.name: tuple(t.shape) for t in src.list_tensors()}
    return {to_logical(n): s for n, s in names.items()}


class Epic4Sources(unittest.TestCase):
    # ---- detection -----------------------------------------------------------------
    def test_detection_of_all_three_layouts(self) -> None:
        self.assertIs(detect_source_kind(GGUF_F32), SourceKind.GGUF)
        self.assertIs(detect_source_kind(GGUF_Q8), SourceKind.GGUF)
        self.assertIs(detect_source_kind(ST_SINGLE), SourceKind.SAFETENSORS_SINGLE)
        self.assertIs(detect_source_kind(ST_SINGLE / "model.safetensors"), SourceKind.SAFETENSORS_SINGLE)
        self.assertIs(detect_source_kind(ST_SHARDED), SourceKind.SAFETENSORS_SHARDED)
        self.assertIs(detect_source_kind(ST_SHARDED / INDEX_FILENAME), SourceKind.SAFETENSORS_SHARDED)

    def test_detection_ignores_file_extension(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            disguised = Path(t) / "weights.dat"
            # a real tiny GGUF header disguised as .dat
            disguised.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            self.assertIs(detect_source_kind(disguised), SourceKind.GGUF)
            junk = Path(t) / "model.gguf"
            junk.write_bytes(b"this is not a model at all")
            with self.assertRaises(InvalidModelError):
                detect_source_kind(junk)

    # ---- every layout opens, lists, reads --------------------------------------------
    def test_all_layouts_open_and_expose_21_tensors(self) -> None:
        for path, fmt in ((GGUF_F32, "gguf"), (ST_SINGLE, "safetensors"), (ST_SHARDED, "safetensors")):
            with open_tensor_source(path) as src:
                self.assertEqual(src.format_name(), fmt, path)
                tensors = src.list_tensors()
                self.assertEqual(len(tensors), 21, path)
                for t in tensors:
                    view = src.read_tensor_view(t.name)
                    try:
                        self.assertEqual(len(view), t.nbytes, f"{path.name}:{t.name}")
                        self.assertTrue(view.readonly)
                    finally:
                        view.release()

    def test_unknown_tensor_name_raises_keyerror_on_every_layout(self) -> None:
        for path in (GGUF_F32, ST_SINGLE, ST_SHARDED):
            with open_tensor_source(path) as src:
                with self.assertRaises(KeyError, msg=str(path)):
                    src.read_tensor_view("no.such.tensor")

    # ---- cross-format parity ---------------------------------------------------------------
    def test_identical_logical_names_and_shapes_across_formats(self) -> None:
        with open_tensor_source(GGUF_F32) as g, open_tensor_source(ST_SINGLE) as s, open_tensor_source(ST_SHARDED) as sh:
            lg, ls, lsh = _logical_shapes(g), _logical_shapes(s), _logical_shapes(sh)
        self.assertEqual(len(lg), 21)
        self.assertEqual(lg, ls)
        self.assertEqual(ls, lsh)

    def test_sharded_is_byte_identical_to_single_safetensors(self) -> None:
        with open_tensor_source(ST_SINGLE) as s, open_tensor_source(ST_SHARDED) as sh:
            a, b = inspect_source(s), inspect_source(sh)
        self.assertEqual(a["tensors"], b["tensors"])
        self.assertEqual(a["fingerprint"], b["fingerprint"])
        self.assertEqual(a["total_bytes"], b["total_bytes"])

    def test_f32_gguf_weights_match_safetensors_weights(self) -> None:
        with open_tensor_source(GGUF_F32) as g, open_tensor_source(ST_SINGLE) as s:
            ig, is_ = inspect_source(g), inspect_source(s)
        by_logical_g = {to_logical(n): m["sha256"] for n, m in ig["tensors"].items()}
        by_logical_s = {to_logical(n): m["sha256"] for n, m in is_["tensors"].items()}
        self.assertEqual(by_logical_g, by_logical_s)

    def test_q8_gguf_is_smaller_and_int8_quantized(self) -> None:
        with open_tensor_source(GGUF_F32) as f, open_tensor_source(GGUF_Q8) as q:
            rf, rq = inspect_source(f), inspect_source(q)
        self.assertLess(rq["total_bytes"], rf["total_bytes"])
        self.assertEqual(rf["dtypes"], {"F32": 21})
        self.assertEqual(rq["dtypes"], {"F32": 5, "I8": 16})  # 16 projection matrices stored as int8
        self.assertEqual(set(rf["tensors"]), set(rq["tensors"]))

    def test_inspect_is_deterministic(self) -> None:
        with open_tensor_source(ST_SHARDED) as a:
            first = inspect_source(a)
        with open_tensor_source(ST_SHARDED) as b:
            second = inspect_source(b)
        self.assertEqual(first["fingerprint"], second["fingerprint"])

    # ---- sharded behaviour ---------------------------------------------------------------------
    def test_sharded_opens_shards_lazily(self) -> None:
        with open_tensor_source(ST_SHARDED) as sh:
            self.assertIsInstance(sh, ShardedTensorSource)
            self.assertEqual(sh.opened_shards, [])
            self.assertEqual(len(sh.shard_names), 2)
            first = sh.shard_names[0]
            name = next(t for t, s in sh._weight_map.items() if s == first)
            sh.read_tensor_view(name).release()
            self.assertEqual(sh.opened_shards, [first])

    def test_golden_sharded_checkpoint_diagnoses_clean(self) -> None:
        with ShardedSafetensorsSource(ST_SHARDED) as src:
            self.assertEqual(src.diagnose_shards(), [])
            self.assertEqual(src.validate_total_size(), 427264)

    def test_missing_shard_is_reported_with_shard_and_tensors(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            root = Path(t)
            shutil.copy(ST_SHARDED / INDEX_FILENAME, root / INDEX_FILENAME)  # index only, no weights
            with self.assertRaises(InvalidModelError) as cm:
                open_tensor_source(root)
            self.assertIn("MISSING_SHARD", str(cm.exception.cause))
            self.assertIn("model-00001-of-00002.safetensors", str(cm.exception.cause))
            with ShardedSafetensorsSource(root) as diag:
                probs = diag.diagnose_shards()
            self.assertEqual({type(p) for p in probs}, {MissingShardError})
            self.assertEqual(sorted(p.shard for p in probs), sorted(set(json.loads((root / INDEX_FILENAME).read_text())["weight_map"].values())))

    def test_index_pointing_outside_directory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            idx = Path(t) / INDEX_FILENAME
            idx.write_text(json.dumps({"weight_map": {"w": "../escape.safetensors"}}), encoding="utf-8")
            with self.assertRaises(InvalidModelError):
                open_tensor_source(idx)

    def test_corrupt_second_shard_is_caught_when_touched(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            root = Path(t)
            for f in ST_SHARDED.iterdir():
                if f.name.endswith(".json"):
                    shutil.copy(f, root / f.name)
            # no weights are copied: shard 1 stays absent, shard 2 is a 3-byte junk file
            s1, s2 = sorted(set(json.loads((root / INDEX_FILENAME).read_text())["weight_map"].values()))
            (root / s2).write_bytes(b"\x01\x02\x03")
            with ShardedSafetensorsSource(root) as diag:
                probs = {p.shard: p for p in diag.diagnose_shards()}
            self.assertEqual({k: type(v) for k, v in probs.items()}, {s1: MissingShardError, s2: CorruptShardError})
            self.assertEqual((probs[s1].code, probs[s2].code), ("MISSING_SHARD", "CORRUPT_SHARD"))
            self.assertTrue(probs[s2].tensors)

    # ---- corrupt fixtures --------------------------------------------------------------------------
    def test_corrupt_fixtures_raise_typed_errors_and_leak_nothing(self) -> None:
        bad = [CORRUPT / "bad_magic.gguf", CORRUPT / "truncated.gguf", CORRUPT / "bad_header.safetensors"]
        for p in bad:
            self.assertTrue(p.is_file(), p)
        for _ in range(3):  # warm-up
            for p in bad:
                try:
                    open_tensor_source(p)
                except AtlasError:
                    pass
        gc.collect()
        before = process_handle_count()
        for _ in range(50):
            for p in bad:
                with self.assertRaises(AtlasError, msg=p.name):
                    open_tensor_source(p)
        gc.collect()
        after = process_handle_count()
        if before is not None:
            self.assertLessEqual(after, before, f"handles {before}->{after}")

    def test_bad_paths_raise_invalid_model(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            for bad in (Path(t) / "nope.gguf", Path(t)):  # missing file, empty dir
                with self.assertRaises(InvalidModelError, msg=str(bad)):
                    open_tensor_source(bad)

    # ---- no-copy / lifetime / integrity across the whole suite ------------------------------------------
    def test_full_epic4_pass_writes_and_copies_nothing(self) -> None:
        with NoCopyAudit(FX) as audit:
            for p in (GGUF_F32, GGUF_Q8, ST_SINGLE, ST_SHARDED):
                with open_tensor_source(p) as src:
                    inspect_source(src)
            for p in (CORRUPT / "bad_magic.gguf", CORRUPT / "truncated.gguf"):
                with self.assertRaises(AtlasError):
                    open_tensor_source(p)
        self.assertTrue(audit.report.ok, audit.report.summary())
        self.assertEqual((audit.report.added, audit.report.removed, audit.report.modified), ([], [], []))

    def test_lifetime_manager_with_factory_releases_handles_over_100_cycles(self) -> None:
        mgr = SourceLifetimeManager(opener=lambda p: open_tensor_source(p))
        names: list[str] = []
        with mgr.acquire(GGUF_F32) as lease:
            names = [t.name for t in lease.source.list_tensors()]

        def cycle(i: int) -> None:
            with mgr.acquire(GGUF_F32) as ls:
                with ls.view(names[i % len(names)]) as v:
                    _ = bytes(v.memory[:4])

        for i in range(5):
            cycle(i)
        gc.collect()
        before = process_handle_count()
        for i in range(100):
            cycle(i)
        gc.collect()
        after = process_handle_count()
        self.assertEqual(mgr.stats()["open_sources"], 0)
        self.assertEqual(mgr.stats()["pending_close"], 0)
        if before is not None:
            self.assertLessEqual(after, before)

    def test_integrity_check_rejects_modified_copy_before_buffer(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            tiny = Path(t) / "tiny.st"
            tiny.write_bytes(b"x" * 64)
            rec = integrity.register(tiny)
            self.assertEqual(len(integrity.prepare_execution(rec)), 64)
            tiny.write_bytes(b"y" * 65)
            with self.assertRaises(integrity.IntegrityError) as cm:
                integrity.prepare_execution(rec)
            self.assertEqual(cm.exception.code, "changed")

    def test_name_map_resolves_every_source_name(self) -> None:
        for p in (GGUF_F32, ST_SINGLE, ST_SHARDED):
            with open_tensor_source(p) as src:
                mapped = map_names(t.name for t in src.list_tensors())
            self.assertEqual(len(mapped), 21, p)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Epic4Sources)
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(suite)
    ok = result.wasSuccessful() and result.testsRun >= 18 and not result.skipped
    print(f"ATLAS-078 {'PASS' if ok else 'FAIL'} ({result.testsRun} tests, {len(result.skipped)} skipped)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
