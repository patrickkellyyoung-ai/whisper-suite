"""Tests for the ATLAS-025 permission & symlink safety validator."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas import source_monitor as sm  # noqa: E402
from atlas.source_monitor import SafetyStatus, validate_source_path  # noqa: E402


class SourceSafetyTests(unittest.TestCase):
    def setUp(self):
        self.base = tempfile.mkdtemp(prefix="atlas025_test_")
        self.addCleanup(shutil.rmtree, self.base, True)
        self.root = os.path.join(self.base, "models")
        self.outside = os.path.join(self.base, "elsewhere")
        os.makedirs(self.root)
        os.makedirs(self.outside)
        self.good = os.path.join(self.root, "m.gguf")
        Path(self.good).write_bytes(b"GGUF")
        self.secret = os.path.join(self.outside, "secret.bin")
        Path(self.secret).write_bytes(b"x")

    def _link(self, target, name):
        link = os.path.join(self.root, name)
        if not sm._make_link(target, link):
            self.skipTest("host cannot create symlinks or junctions")
        return link

    def test_file_inside_root_is_safe(self):
        r = validate_source_path(self.good, [self.root])
        self.assertEqual(r.status, SafetyStatus.SAFE)
        self.assertTrue(r.ok)
        self.assertEqual(os.path.normcase(r.resolved), os.path.normcase(os.path.realpath(self.good)))

    def test_directory_inside_root_is_safe(self):
        self.assertEqual(validate_source_path(self.root, [self.root]).status, SafetyStatus.SAFE)

    def test_no_roots_means_no_restriction(self):
        self.assertEqual(validate_source_path(self.secret, None).status, SafetyStatus.SAFE)

    def test_empty_root_list_allows_nothing(self):
        self.assertEqual(validate_source_path(self.good, []).status, SafetyStatus.OUTSIDE_ROOT)

    def test_missing_file_is_invalid(self):
        r = validate_source_path(os.path.join(self.root, "nope.gguf"), [self.root])
        self.assertEqual(r.status, SafetyStatus.INVALID)
        self.assertIn("does not exist", r.reason)

    def test_dotdot_traversal_is_outside_root(self):
        p = os.path.join(self.root, "..", "elsewhere", "secret.bin")
        r = validate_source_path(p, [self.root])
        self.assertEqual(r.status, SafetyStatus.OUTSIDE_ROOT)
        self.assertIn("traversal", r.reason)

    def test_traversal_to_nonexistent_target_still_outside_root(self):
        p = os.path.join(self.root, "..", "elsewhere", "ghost.bin")
        self.assertEqual(validate_source_path(p, [self.root]).status, SafetyStatus.OUTSIDE_ROOT)

    def test_sibling_with_shared_prefix_is_not_inside(self):
        sibling = self.root + "2"
        os.makedirs(sibling)
        f = os.path.join(sibling, "m.gguf")
        Path(f).write_bytes(b"GGUF")
        self.assertEqual(validate_source_path(f, [self.root]).status, SafetyStatus.OUTSIDE_ROOT)

    def test_multiple_roots_any_match_wins(self):
        r = validate_source_path(self.secret, [self.root, self.outside])
        self.assertEqual(r.status, SafetyStatus.SAFE)

    def test_broken_link_is_invalid_not_exception(self):
        target = os.path.join(self.base, "gone")
        os.makedirs(target)
        link = self._link(target, "broken")
        os.rmdir(target)
        r = validate_source_path(link, [self.root])
        self.assertEqual(r.status, SafetyStatus.INVALID)
        self.assertTrue(r.is_link)

    def test_link_escaping_root_is_outside_root(self):
        link = self._link(self.outside, "escape")
        r = validate_source_path(link, [self.root])
        self.assertEqual(r.status, SafetyStatus.OUTSIDE_ROOT)
        self.assertTrue(r.is_link)
        self.assertIn("escapes", r.reason)

    def test_link_staying_inside_root_is_safe(self):
        inner = os.path.join(self.root, "real_dir")
        os.makedirs(inner)
        link = self._link(inner, "alias")
        r = validate_source_path(link, [self.root])
        self.assertEqual(r.status, SafetyStatus.SAFE)
        self.assertTrue(r.is_link)

    def test_permission_denied_on_unreadable_file(self):
        real_open = open

        def deny(path, *a, **kw):
            if os.path.normcase(str(path)) == os.path.normcase(os.path.realpath(self.good)):
                raise PermissionError(13, "Permission denied")
            return real_open(path, *a, **kw)

        with mock.patch("builtins.open", deny):
            r = validate_source_path(self.good, [self.root])
        self.assertEqual(r.status, SafetyStatus.PERMISSION_DENIED)

    def test_permission_denied_while_resolving(self):
        real = os.path.realpath

        def flaky(p, *a, **kw):
            if kw.get("strict"):
                raise PermissionError(13, "denied")
            return real(p)

        with mock.patch("os.path.realpath", flaky):
            r = validate_source_path(self.good, [self.root])
        self.assertEqual(r.status, SafetyStatus.PERMISSION_DENIED)

    def test_check_readable_false_skips_open(self):
        with mock.patch("builtins.open", side_effect=PermissionError):
            r = validate_source_path(self.good, [self.root], check_readable=False)
        self.assertEqual(r.status, SafetyStatus.SAFE)

    def test_hostile_inputs_never_raise(self):
        for bad in ["", "   ", "a\x00b", None, 42, b"\xff\xfe", object()]:
            r = validate_source_path(bad, [self.root])
            self.assertEqual(r.status, SafetyStatus.INVALID, repr(bad))
            self.assertTrue(r.reason)

    def test_pathlike_and_bytes_accepted(self):
        self.assertTrue(validate_source_path(Path(self.good), [Path(self.root)]).ok)
        self.assertTrue(validate_source_path(os.fsencode(self.good), [self.root]).ok)

    def test_to_dict_is_json_serialisable(self):
        import json
        d = validate_source_path(self.good, [self.root]).to_dict()
        self.assertEqual(json.loads(json.dumps(d))["status"], "SAFE")

    def test_cli_exit_codes(self):
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(sm.main(["safety", self.good, "--root", self.root, "--json"]), 0)
            self.assertEqual(sm.main(["safety", self.secret, "--root", self.root]), 1)

    def test_selftest_prints_pass_token(self):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sm.main(["safety"])
        self.assertEqual(rc, 0)
        self.assertIn(sm.SAFETY_PASS_TOKEN, buf.getvalue())

    def test_default_run_emits_both_ticket_tokens(self):
        """Merged file: ATLAS-024's self-check must still run alongside ours."""
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = sm.main([])
        self.assertEqual(rc, 0)
        self.assertIn("ATLAS024_SOURCE_MONITOR_OK", buf.getvalue())
        self.assertIn(sm.SAFETY_PASS_TOKEN, buf.getvalue())


if __name__ == "__main__":
    unittest.main()
