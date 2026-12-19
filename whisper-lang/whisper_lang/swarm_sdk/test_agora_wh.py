"""WHISP2-106-R2: test suite for Agora receipt minting from real .wh smoke tests.

Each test writes genuine Whisper Lang programs to a temporary directory, runs them
natively through agora_wh_runner (the Whisper VM, not Python), and checks the sealed
receipt payload that the Agora smoke/finish path consumes. Nothing is mocked: a failing
assert in a .wh program must surface as a failed receipt.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import agora_wh_runner as R  # noqa: E402

GOOD_WH = '''# token: WHISP2_106_OK
fn add(a: Int, b: Int) -> Int:
    return a + b

fn main():
    let r = add(2, 3)
    assert(r == 5)
    print("WHISP2_106_OK")
    return true
'''

FAILING_ASSERT_WH = '''fn main():
    let r = 1 + 1
    assert(r == 3)
    return true
'''

RETURNS_FALSE_WH = '''fn main():
    return false
'''

WRONG_TOKEN_WH = '''# token: WHISP2_106_OK
fn main():
    print("SOMETHING_ELSE_OK")
    return true
'''

RETURN_TRUE_NO_TOKEN_WH = '''fn main():
    return true
'''

COMMENT_ONLY_WH = '''# nothing to run here
# still nothing
'''


class WhReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="whisp2_106_")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _write(self, name, text):
        p = Path(self.tmp) / name
        # write exact bytes so on-disk sha256 matches the runner's text hash (no CRLF translation)
        p.write_bytes(text.encode("utf-8"))
        return p

    def test_passing_program_with_declared_token_is_a_passing_receipt(self):
        p = self._write("good.wh", GOOD_WH)
        res = R.run_wh_test(p)
        self.assertTrue(res.passed, res.error)
        self.assertTrue(res.token_present)
        self.assertEqual(res.token, "WHISP2_106_OK")
        self.assertIn("WHISP2_106_OK", res.output)
        self.assertEqual(res.returncode, 0)
        self.assertIsNone(res.error)

    def test_failing_assert_is_a_failed_receipt(self):
        res = R.run_wh_test(self._write("assert_fail.wh", FAILING_ASSERT_WH))
        self.assertFalse(res.passed)
        self.assertEqual(res.returncode, 1)
        self.assertIsNotNone(res.error)

    def test_main_returning_false_is_a_failed_receipt(self):
        res = R.run_wh_test(self._write("returns_false.wh", RETURNS_FALSE_WH))
        self.assertFalse(res.passed)
        self.assertEqual(res.returncode, 1)

    def test_wrong_token_in_output_fails_even_if_main_returns_true(self):
        res = R.run_wh_test(self._write("wrong_token.wh", WRONG_TOKEN_WH))
        self.assertFalse(res.passed)
        self.assertFalse(res.token_present)
        self.assertIn("SOMETHING_ELSE_OK", res.output)

    def test_no_declared_token_passes_on_true_return(self):
        res = R.run_wh_test(self._write("no_token.wh", RETURN_TRUE_NO_TOKEN_WH))
        self.assertTrue(res.passed, res.error)
        self.assertIsNone(res.token)
        self.assertTrue(res.token_present)

    def test_explicit_token_argument_overrides_declaration(self):
        p = self._write("override.wh", GOOD_WH)
        res = R.run_wh_test(p, token="WHISP2_106_OK")
        self.assertTrue(res.passed)
        bad = R.run_wh_test(p, token="NOT_PRINTED_OK")
        self.assertFalse(bad.passed)

    def test_smoke_payload_carries_sha_matching_the_file(self):
        p = self._write("sha.wh", GOOD_WH)
        res = R.run_wh_test(p)
        payload = res.to_smoke_payload()
        expected = hashlib.sha256(p.read_bytes()).hexdigest()
        self.assertEqual(payload["deliverable_info"]["sha256"], expected)
        self.assertEqual(payload["deliverable_info"]["language"], "wh")
        self.assertEqual(payload["kind"], "wh-smoke")
        self.assertEqual(payload["output_sha256"], hashlib.sha256(res.output.encode("utf-8")).hexdigest())
        json.loads(res.to_json())

    def test_receipt_entry_and_files_for_finish_ticket(self):
        p = self._write("finish.wh", GOOD_WH)
        res = R.run_wh_test(p)
        entry = res.to_receipt_entry()
        self.assertTrue(entry["ok"])
        self.assertIn("WHISP2_106_OK", entry["output_tail"])
        files = res.to_receipt_files()
        self.assertEqual(files, [{"path": str(p.resolve()), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}])

    def test_failed_run_receipt_entry_is_not_ok(self):
        res = R.run_wh_test(self._write("fail_entry.wh", FAILING_ASSERT_WH))
        self.assertFalse(res.to_receipt_entry()["ok"])

    def test_run_id_is_deterministic_and_validated(self):
        p = self._write("rid.wh", GOOD_WH)
        a = R.run_wh_test(p)
        b = R.run_wh_test(p)
        self.assertEqual(a.run_id, b.run_id)
        self.assertTrue(a.run_id.startswith("smoke-"))
        custom = R.run_wh_test(p, run_id="custom-106-run")
        self.assertEqual(custom.run_id, "custom-106-run")
        with self.assertRaises(R.WhRunnerError):
            R.run_wh_test(p, run_id="bad id with spaces")

    def test_missing_file_raises(self):
        with self.assertRaises(R.WhRunnerError):
            R.run_wh_test(Path(self.tmp) / "does_not_exist.wh")

    def test_comment_only_file_is_rejected_as_empty(self):
        with self.assertRaises(R.WhRunnerError):
            R.run_wh_test(self._write("comments.wh", COMMENT_ONLY_WH))

    def test_declared_token_parsing(self):
        self.assertEqual(R.declared_token("# token: ABC_OK\nfn main(){}"), "ABC_OK")
        self.assertEqual(R.declared_token("// pass-token: XYZ_OK\n"), "XYZ_OK")
        self.assertIsNone(R.declared_token("fn main(){}"))

    def test_suite_mixes_passing_and_failing_with_exact_counts(self):
        paths = [
            self._write("s_good.wh", GOOD_WH),
            self._write("s_bad.wh", FAILING_ASSERT_WH),
            self._write("s_ret.wh", RETURN_TRUE_NO_TOKEN_WH),
        ]
        suite = R.run_wh_suite(paths)
        self.assertFalse(suite["passed"])
        self.assertEqual(suite["total"], 3)
        self.assertEqual(suite["passed_count"], 2)
        self.assertEqual(suite["failed_count"], 1)
        self.assertEqual(len(suite["results"]), 3)

    def test_suite_fail_fast_stops_after_first_failure(self):
        paths = [
            self._write("ff_bad.wh", FAILING_ASSERT_WH),
            self._write("ff_good.wh", GOOD_WH),
        ]
        suite = R.run_wh_suite(paths, fail_fast=True)
        self.assertEqual(suite["total"], 1)
        self.assertFalse(suite["passed"])

    def test_empty_suite_rejected(self):
        with self.assertRaises(R.WhRunnerError):
            R.run_wh_suite([])


def main() -> int:
    import unittest as ut
    suite = ut.defaultTestLoader.loadTestsFromTestCase(WhReceiptTests)
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("WHISP2_106_OK: .wh Agora receipt suite verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
