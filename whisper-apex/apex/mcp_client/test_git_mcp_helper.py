"""Tests for apex/mcp_client/git_mcp_helper.py (APEX2-051-R2).

Run:  python -I apex\\mcp_client\\test_git_mcp_helper.py   (prints APEX2-051-R2 PASS)
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.mcp_client.git_mcp_helper import (  # noqa: E402
    GitBridgeError,
    GitMCPHelper,
    build_git_argv,
    parse_log,
    parse_status_porcelain_z,
    validate_ref,
)

GIT = shutil.which("git")


class RefValidationTests(unittest.TestCase):
    def test_accepts_normal_refs(self):
        for ref in ("main", "feature/x-1", "v1.2.3", "release_2026"):
            self.assertEqual(validate_ref(ref), ref)

    def test_rejects_option_like_and_traversal_refs(self):
        for bad in ("--output=/tmp/x", "-n", "a..b", "x/", "x.lock", "", "a b", "a;rm", None):
            with self.assertRaises(GitBridgeError, msg=repr(bad)):
                validate_ref(bad)


class ArgvTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.repo = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_argv_pins_repo_with_dash_C_and_is_a_list(self):
        argv = build_git_argv(self.repo, "status", ["--porcelain=v1"])
        self.assertIsInstance(argv, list)
        self.assertEqual(argv[:3], ["git", "-C", str(Path(self.repo))])
        self.assertEqual(argv[3], "status")

    def test_write_subcommands_are_not_allowed(self):
        for sub in ("commit", "push", "reset", "checkout", "config", "clean", "rm"):
            with self.assertRaises(GitBridgeError, msg=sub):
                build_git_argv(self.repo, sub, [])

    def test_unknown_flags_rejected(self):
        with self.assertRaises(GitBridgeError):
            build_git_argv(self.repo, "status", ["--exec=evil"])
        with self.assertRaises(GitBridgeError):
            build_git_argv(self.repo, "log", ["--output=/etc/x"])

    def test_log_count_and_pretty_flags_allowed(self):
        argv = build_git_argv(self.repo, "log", ["-n25", "--pretty=format:%H%x1f%s"])
        self.assertIn("-n25", argv)

    def test_missing_repo_directory_rejected(self):
        with self.assertRaises(GitBridgeError):
            build_git_argv(str(Path(self.repo) / "nope"), "status", [])

    def test_non_string_argument_rejected(self):
        with self.assertRaises(GitBridgeError):
            build_git_argv(self.repo, "log", [5])


class PorcelainParsingTests(unittest.TestCase):
    def test_modified_untracked_and_spaces_in_paths(self):
        out = b" M src/a.py\x00?? notes with space.md\x00"
        entries = parse_status_porcelain_z(out)
        self.assertEqual([e.path for e in entries], ["src/a.py", "notes with space.md"])
        self.assertEqual((entries[0].index, entries[0].worktree), (" ", "M"))
        self.assertTrue(entries[1].is_untracked)

    def test_rename_consumes_original_path_field(self):
        out = b"R  new name.txt\x00old name.txt\x00 M after.py\x00"
        entries = parse_status_porcelain_z(out)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0].path, "new name.txt")
        self.assertEqual(entries[0].orig_path, "old name.txt")
        self.assertEqual(entries[1].path, "after.py")

    def test_copy_record_also_consumes_original(self):
        entries = parse_status_porcelain_z(b"C  copy.py\x00source.py\x00")
        self.assertEqual(entries[0].orig_path, "source.py")

    def test_conflict_detection(self):
        entries = parse_status_porcelain_z(b"UU merge.txt\x00AA both.txt\x00")
        self.assertTrue(all(e.is_conflicted for e in entries))

    def test_empty_output_is_no_changes(self):
        self.assertEqual(parse_status_porcelain_z(b""), [])

    def test_malformed_record_raises(self):
        with self.assertRaises(GitBridgeError):
            parse_status_porcelain_z(b"XX\x00")
        with self.assertRaises(GitBridgeError):
            parse_status_porcelain_z(b"R  new.txt\x00")  # rename with no original


class LogParsingTests(unittest.TestCase):
    def test_parses_fields_with_unit_separator(self):
        text = "abc123\x1fAda\x1fMon Dec 1\x1fFix parser\ndef456\x1fLin\x1fTue Dec 2\x1fAdd tests\n"
        entries = parse_log(text)
        self.assertEqual(entries[0].commit, "abc123")
        self.assertEqual(entries[1].subject, "Add tests")
        self.assertEqual(len(entries), 2)

    def test_malformed_log_line_raises(self):
        with self.assertRaises(GitBridgeError):
            parse_log("only-one-field\n")

    def test_blank_lines_ignored(self):
        self.assertEqual(parse_log("\n\n"), [])


class HelperWithFakeRunnerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.repo = self._tmp.name
        self.calls = []

    def tearDown(self):
        self._tmp.cleanup()

    def _runner(self, output: bytes):
        def run(argv):
            self.calls.append(argv)
            return output
        return run

    def test_status_uses_porcelain_z_and_parses(self):
        helper = GitMCPHelper(self.repo, runner=self._runner(b" M a.py\x00"))
        entries = helper.status()
        self.assertEqual(entries[0].path, "a.py")
        self.assertIn("-z", self.calls[0])
        self.assertIn("--porcelain=v1", self.calls[0])

    def test_log_validates_ref_and_count(self):
        helper = GitMCPHelper(self.repo, runner=self._runner(b""))
        with self.assertRaises(GitBridgeError):
            helper.log(max_count=0)
        with self.assertRaises(GitBridgeError):
            helper.log(max_count=501)
        with self.assertRaises(GitBridgeError):
            helper.log(ref="--evil")
        self.assertEqual(self.calls, [])

    def test_log_passes_validated_ref(self):
        out = b"h\x1fA\x1fD\x1fS\n"
        helper = GitMCPHelper(self.repo, runner=self._runner(out))
        entries = helper.log(max_count=5, ref="main")
        self.assertEqual(entries[0].subject, "S")
        self.assertIn("main", self.calls[0])


@unittest.skipUnless(GIT, "git executable not available on PATH")
class RealGitTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.repo = Path(self._tmp.name)
        self._git("init", "-q")
        self._git("config", "user.email", "t@example.invalid")
        self._git("config", "user.name", "Tester")
        (self.repo / "tracked.txt").write_text("one\n", encoding="utf-8")
        self._git("add", "tracked.txt")
        self._git("commit", "-q", "-m", "first commit")

    def tearDown(self):
        self._tmp.cleanup()

    def _git(self, *args):
        return subprocess.run(
            [GIT, "-C", str(self.repo), *args], capture_output=True, check=True
        ).stdout

    def test_real_status_sees_modified_and_untracked(self):
        (self.repo / "tracked.txt").write_text("two\n", encoding="utf-8")
        (self.repo / "new file.md").write_text("x", encoding="utf-8")
        entries = GitMCPHelper(str(self.repo)).status()
        by_path = {e.path: e for e in entries}
        self.assertEqual(by_path["tracked.txt"].worktree, "M")
        self.assertTrue(by_path["new file.md"].is_untracked)

    def test_real_status_clean_repo_is_empty(self):
        self.assertEqual(GitMCPHelper(str(self.repo)).status(), [])

    def test_real_log_returns_commit_subject(self):
        entries = GitMCPHelper(str(self.repo)).log(max_count=5)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].subject, "first commit")
        self.assertEqual(entries[0].author, "Tester")

    def test_real_rename_is_reported_with_original(self):
        self._git("mv", "tracked.txt", "renamed.txt")
        entries = GitMCPHelper(str(self.repo)).status()
        renamed = [e for e in entries if e.index == "R"]
        self.assertEqual(len(renamed), 1)
        self.assertEqual(renamed[0].path, "renamed.txt")
        self.assertEqual(renamed[0].orig_path, "tracked.txt")

    def test_real_failure_surfaces_as_bridge_error(self):
        bogus = GitMCPHelper(str(self.repo / "missing-dir"))
        with self.assertRaises(GitBridgeError):
            bogus.status()


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-051-R2 PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
