"""Behavioural tests for result_spiller."""
import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import result_spiller as R  # noqa: E402


class SpillerTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="spiller_test_")
        self.spiller = R.ResultSpiller(self.dir, inline_limit=64, preview_bytes=16)

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_small_result_passes_through_unchanged(self):
        out = self.spiller.spill("hello")
        self.assertFalse(out.spilled)
        self.assertEqual(out.inline_text, "hello")
        self.assertIsNone(out.artifact_path)
        self.assertEqual(os.listdir(self.dir), [])

    def test_exact_limit_is_not_spilled(self):
        text = "a" * 64
        out = self.spiller.spill(text)
        self.assertFalse(out.spilled)

    def test_one_over_limit_spills(self):
        out = self.spiller.spill("a" * 65)
        self.assertTrue(out.spilled)

    def test_large_result_full_content_stored_byte_exact(self):
        text = "line\n" * 200
        out = self.spiller.spill(text)
        with open(out.artifact_path, "rb") as fh:
            self.assertEqual(fh.read(), text.encode("utf-8"))
        self.assertTrue(R.verify_artifact(out.artifact_path, out.sha256))

    def test_preview_is_capped_and_marks_truncation(self):
        out = self.spiller.spill("x" * 1000)
        self.assertLess(len(out.inline_text), 1000)
        self.assertIn("truncated", out.inline_text)
        self.assertEqual(out.truncated_bytes, 1000 - 16)

    def test_preview_never_splits_utf8_character(self):
        # Each 'é' is 2 bytes; a 16-byte cap must not cut one in half.
        out = self.spiller.spill("é" * 500)
        head = out.inline_text.split("\n\n[truncated")[0]
        head.encode("utf-8")  # raises if a character was split
        self.assertLessEqual(len(head.encode("utf-8")), 16)

    def test_identical_results_share_one_artifact(self):
        a = self.spiller.spill("z" * 300)
        b = self.spiller.spill("z" * 300)
        self.assertEqual(a.artifact_path, b.artifact_path)
        self.assertEqual(len(os.listdir(self.dir)), 1)

    def test_dict_result_serialised_deterministically(self):
        payload = {"b": 2, "a": list(range(100))}
        out = self.spiller.spill(payload)
        self.assertTrue(out.spilled)
        with open(out.artifact_path, encoding="utf-8") as fh:
            self.assertEqual(json.loads(fh.read()), payload)

    def test_non_serialisable_result_rejected(self):
        with self.assertRaises(TypeError):
            self.spiller.spill({"x": object()})

    def test_verify_detects_tampered_artifact(self):
        out = self.spiller.spill("q" * 300)
        with open(out.artifact_path, "ab") as fh:
            fh.write(b"!")
        self.assertFalse(R.verify_artifact(out.artifact_path, out.sha256))

    def test_verify_missing_file_is_false(self):
        self.assertFalse(R.verify_artifact(os.path.join(self.dir, "nope.txt"), "0" * 64))

    def test_invalid_limits_rejected(self):
        with self.assertRaises(ValueError):
            R.ResultSpiller(self.dir, inline_limit=10, preview_bytes=20)
        with self.assertRaises(ValueError):
            R.ResultSpiller(self.dir, inline_limit=-1)


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=2)
    ok = result.result.wasSuccessful()
    if ok:
        print("RESULT_SPILLER_TESTS: PASS")
    sys.exit(0 if ok else 1)
