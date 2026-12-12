"""ATLAS-074: opening and reading a sharded safetensors model creates zero merged files.

The NoCopyAudit snapshots (path, size, mtime) around the real operation.  Because mtime
and size could in principle be preserved by a sneaky copier, every positive test is
backed by two independent checks: SHA-256 of every file in the model directory before
and after, and a redirected temp directory that must remain empty (a hidden temp copy of
the weights would land there).  Negative controls prove the auditor really catches a
merge, a renamed copy, a modification and a deletion, so "0 weight writes" is a
measurement and not a vacuous pass.

Run directly (``python tests/test_st_nocopy.py``) to execute the suite and print the pass
token ``ATLAS_074_NOCOPY_PASS``.
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.nocopy_audit import NoCopyAudit, audit, is_weight_file, snapshot  # noqa: E402
from atlas.sources.factory import (  # noqa: E402
    ShardedTensorSource, SourceKind, detect_source_kind, inspect_source, open_tensor_source,
)

PASS_TOKEN = "ATLAS_074_NOCOPY_PASS"
FX = Path(__file__).resolve().parents[1] / "fixtures" / "golden_llama_tiny"
SHARDED = FX / "sharded_safetensors"


def tree_hashes(root):
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def weight_files(snap):
    return sorted(p for p in snap if is_weight_file(p))


def build_st(tensors):
    header, blob, cur = {}, b"", 0
    for name, shape, raw in tensors:
        header[name] = {"dtype": "F32", "shape": list(shape), "data_offsets": [cur, cur + len(raw)]}
        blob += raw
        cur += len(raw)
    hb = json.dumps(header).encode()
    return struct.pack("<Q", len(hb)) + hb + blob


def exercise(model_dir):
    """The full real workload: open, list, read every tensor three ways, inspect, close."""
    with open_tensor_source(model_dir) as src:
        assert isinstance(src, ShardedTensorSource)
        infos = src.list_tensors()
        for t in infos:
            mv = src.read_tensor_view(t.name)
            mv.release()
            arr = src.read_tensor_array(t.name)
            del arr
        report = inspect_source(src)
        zc = src.verify_zero_copy()
    return infos, report, zc


class ShardedNoCopyTests(unittest.TestCase):
    def setUp(self):
        # Redirect tempfile to an empty private dir: any library-made temp copy shows up here.
        self.tmp_redirect = tempfile.mkdtemp(prefix="atlas074_tmp_")
        self.addCleanup(shutil.rmtree, self.tmp_redirect, True)
        patcher = mock.patch.object(tempfile, "tempdir", self.tmp_redirect)
        patcher.start()
        self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {"TMP": self.tmp_redirect, "TEMP": self.tmp_redirect,
                                           "TMPDIR": self.tmp_redirect})
        env.start()
        self.addCleanup(env.stop)

    def test_fixture_really_is_a_two_shard_checkpoint(self):
        self.assertEqual(detect_source_kind(SHARDED), SourceKind.SAFETENSORS_SHARDED)
        snap = snapshot(SHARDED)
        self.assertEqual(len([p for p in snap if p.endswith(".safetensors")]), 2)

    def test_open_and_read_sharded_model_reports_zero_weight_writes(self):
        with NoCopyAudit(FX) as a:
            infos, report, zc = exercise(SHARDED)
        a.assert_clean()
        rep = a.report
        self.assertTrue(rep.ok, rep.summary())
        self.assertEqual(rep.violations, [])
        self.assertEqual(rep.added, [])
        self.assertEqual(rep.removed, [])
        self.assertEqual(rep.modified, [])
        self.assertEqual(rep.suspected_copies, [])
        self.assertEqual(len(infos), 21)  # the workload genuinely ran
        self.assertEqual(report["tensor_count"], 21)
        self.assertEqual(zc["bytes_copied"], 0)

    def test_content_hashes_of_every_model_file_are_unchanged(self):
        before = tree_hashes(SHARDED)
        exercise(SHARDED)
        after = tree_hashes(SHARDED)
        self.assertEqual(before, after)
        self.assertEqual(len(weight_files(before)), 2)

    def test_whole_fixture_tree_unchanged_by_content_hash(self):
        before = tree_hashes(FX)
        exercise(SHARDED)
        self.assertEqual(before, tree_hashes(FX))

    def test_no_temp_files_were_created_anywhere(self):
        exercise(SHARDED)
        self.assertEqual(list(Path(self.tmp_redirect).rglob("*")), [])

    def test_no_new_files_next_to_the_shards_or_in_the_working_directory(self):
        cwd = Path.cwd()
        before_cwd = snapshot(cwd) if cwd.is_dir() and len(list(cwd.iterdir())) < 5000 else None
        before = sorted(p.name for p in SHARDED.iterdir())
        exercise(SHARDED)
        self.assertEqual(before, sorted(p.name for p in SHARDED.iterdir()))
        if before_cwd is not None:
            diff = audit(before_cwd, snapshot(cwd))
            self.assertEqual(diff.violations, [])

    def test_repeated_open_close_cycles_stay_clean(self):
        with NoCopyAudit(FX) as a:
            for _ in range(5):
                exercise(SHARDED)
        self.assertTrue(a.report.ok, a.report.summary())
        self.assertEqual(a.report.added + a.report.modified + a.report.removed, [])

    def test_read_only_access_even_a_write_attempt_through_the_view_fails(self):
        with open_tensor_source(SHARDED) as src:
            mv = src.read_tensor_view("lm_head.weight")
            with self.assertRaises(TypeError):
                mv[0:1] = b"\xff"
            mv.release()
            arr = src.read_tensor_array("lm_head.weight")
            with self.assertRaises(ValueError):
                arr[0, 0] = 1.0
            del arr


class AuditorCatchesViolationsTests(unittest.TestCase):
    """Negative controls on a throwaway synthetic checkpoint (>= 64 KiB per shard)."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="atlas074_ctl_"))
        self.addCleanup(shutil.rmtree, self.root, True)
        rng = np.random.default_rng(7)
        self.a = rng.standard_normal((130, 130)).astype("<f4")  # 67,600 bytes
        self.b = rng.standard_normal((130, 130)).astype("<f4")
        (self.root / "s1.safetensors").write_bytes(build_st([("a", self.a.shape, self.a.tobytes())]))
        (self.root / "s2.safetensors").write_bytes(build_st([("b", self.b.shape, self.b.tobytes())]))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": self.a.nbytes + self.b.nbytes},
            "weight_map": {"a": "s1.safetensors", "b": "s2.safetensors"}}))

    def test_clean_read_of_synthetic_checkpoint_passes(self):
        with NoCopyAudit(self.root) as aud:
            with open_tensor_source(self.root) as src:
                np.testing.assert_array_equal(src.read_tensor_array("a"), self.a)
                np.testing.assert_array_equal(src.read_tensor_array("b"), self.b)
                inspect_source(src)
        self.assertTrue(aud.report.ok, aud.report.summary())

    def test_a_merge_into_one_weight_file_is_flagged(self):
        with NoCopyAudit(self.root) as aud:
            with open_tensor_source(self.root) as src:
                merged = build_st([("a", self.a.shape, bytes(src.read_tensor_view("a"))),
                                   ("b", self.b.shape, bytes(src.read_tensor_view("b")))])
            (self.root / "merged.safetensors").write_bytes(merged)
        self.assertFalse(aud.report.ok)
        self.assertIn("merged.safetensors", aud.report.added)
        self.assertTrue(any("weight file added" in v for v in aud.report.violations))
        with self.assertRaises(AssertionError):
            aud.assert_clean()

    def test_a_renamed_copy_of_a_shard_is_flagged_as_suspected_copy(self):
        with NoCopyAudit(self.root) as aud:
            shutil.copyfile(self.root / "s1.safetensors", self.root / "cache.dat")
        self.assertFalse(aud.report.ok)
        self.assertEqual(aud.report.suspected_copies[0][0], "cache.dat")

    def test_modifying_a_shard_is_flagged(self):
        with NoCopyAudit(self.root) as aud:
            with open(self.root / "s2.safetensors", "ab") as fh:
                fh.write(b"\x00")
        self.assertFalse(aud.report.ok)
        self.assertEqual(aud.report.modified, ["s2.safetensors"])

    def test_deleting_a_shard_is_flagged(self):
        with NoCopyAudit(self.root) as aud:
            os.remove(self.root / "s1.safetensors")
        self.assertFalse(aud.report.ok)
        self.assertEqual(aud.report.removed, ["s1.safetensors"])

    def test_writing_a_non_weight_file_is_not_a_weight_write(self):
        with NoCopyAudit(self.root) as aud:
            (self.root / "notes.txt").write_text("hello")
        self.assertTrue(aud.report.ok)
        self.assertEqual(aud.report.added, ["notes.txt"])

    def test_the_temp_redirect_would_catch_a_hidden_temp_copy(self):
        tmp = Path(tempfile.mkdtemp(prefix="atlas074_probe_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        with mock.patch.object(tempfile, "tempdir", str(tmp)):
            with tempfile.NamedTemporaryFile(delete=False) as fh:
                fh.write(b"x")
        self.assertEqual(len(list(tmp.iterdir())), 1)  # the probe is sensitive


def main():
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.wasSuccessful():
        print("ATLAS_074_NOCOPY_FAIL")
        return 1
    with NoCopyAudit(FX) as a:
        exercise(SHARDED)
    print(f"sharded fixture: {len(weight_files(snapshot(SHARDED)))} shard files, "
          f"weight writes: {len(a.report.violations)}, added={len(a.report.added)} "
          f"modified={len(a.report.modified)} removed={len(a.report.removed)}")
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    sys.exit(main())
