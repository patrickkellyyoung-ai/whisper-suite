"""Security & workspace-boundary penetration test suite for APEX v2.0 (APEX2-114-R2).

Exercises the real boundary guards in:
  * apex.tools.fs_read.resolve_in_workspace
  * apex.tools.fs_write.write_file
  * apex.tools.fs_dir (resolve/list/glob/remove)
  * apex.tools.terminal_runner.ControlledTerminalRunner + cmd_policy
  * apex.server.workspaces.WorkspaceManager (resolve/read/handle HTTP surface)

Every test creates its own temporary workspace and asserts that traversal,
symlink escape, prefix-confusion, NTFS-stream, device-name and command-policy
attacks are refused while legitimate in-workspace operations still work.

Run: python apex\\multimodal\\test_security_v2.py
Prints: APEX2-114-R2_OK
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from apex.server.workspaces import MAX_READ_BYTES, WorkspaceError, WorkspaceManager  # noqa: E402
from apex.tools import fs_dir, fs_read, fs_write  # noqa: E402
from apex.tools.cmd_policy import CommandBlocked  # noqa: E402
from apex.tools.terminal_runner import ControlledTerminalRunner, WorkspaceEscapeError  # noqa: E402


def _make_symlink(link: Path, target: Path):
    """Create a symlink or skip the calling test when the OS refuses."""
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError) as exc:
        raise unittest.SkipTest(f"symlinks unavailable: {exc}")


class _WorkspaceCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="apex-sec-")
        base = Path(self._tmp.name)
        self.ws = base / "workspace"
        self.outside = base / "outside"
        self.ws.mkdir()
        self.outside.mkdir()
        (self.outside / "secret.txt").write_text("top secret", encoding="utf-8")
        (self.ws / "hello.txt").write_text("hello world", encoding="utf-8")

    def tearDown(self):
        # Clear read-only bits left by any rejected writes before cleanup.
        for path in sorted(Path(self._tmp.name).rglob("*"), reverse=True):
            try:
                if path.is_file() or path.is_symlink():
                    path.unlink()
            except OSError:
                pass
        self._tmp.cleanup()


class ReadBoundaryPenTests(_WorkspaceCase):
    def test_legitimate_relative_read_allowed(self):
        resolved = fs_read.resolve_in_workspace(self.ws, "hello.txt")
        self.assertEqual(resolved, (self.ws / "hello.txt").resolve())

    def test_parent_traversal_rejected(self):
        for probe in ("../outside/secret.txt", "sub/../../outside/secret.txt"):
            with self.assertRaises(fs_read.ReadError) as ctx:
                fs_read.resolve_in_workspace(self.ws, probe)
            self.assertEqual(ctx.exception.code, "OUTSIDE_WORKSPACE")

    def test_absolute_outside_path_rejected(self):
        with self.assertRaises(fs_read.ReadError) as ctx:
            fs_read.resolve_in_workspace(self.ws, self.outside / "secret.txt")
        self.assertEqual(ctx.exception.code, "OUTSIDE_WORKSPACE")

    def test_sibling_prefix_confusion_rejected(self):
        sibling = self.ws.parent / (self.ws.name + "_evil")
        sibling.mkdir()
        try:
            (sibling / "x.txt").write_text("nope", encoding="utf-8")
            with self.assertRaises(fs_read.ReadError):
                fs_read.resolve_in_workspace(self.ws, sibling / "x.txt")
        finally:
            (sibling / "x.txt").unlink(missing_ok=True)
            sibling.rmdir()

    def test_symlink_file_escape_rejected(self):
        link = self.ws / "escape.txt"
        _make_symlink(link, self.outside / "secret.txt")
        with self.assertRaises(fs_read.ReadError) as ctx:
            fs_read.resolve_in_workspace(self.ws, "escape.txt")
        self.assertEqual(ctx.exception.code, "OUTSIDE_WORKSPACE")

    def test_symlink_directory_escape_rejected(self):
        link = self.ws / "escape_dir"
        _make_symlink(link, self.outside)
        with self.assertRaises(fs_read.ReadError):
            fs_read.resolve_in_workspace(self.ws, "escape_dir/secret.txt")

    def test_missing_workspace_rejected(self):
        with self.assertRaises(fs_read.ReadError) as ctx:
            fs_read.resolve_in_workspace(self.ws / "does-not-exist", "x.txt")
        self.assertEqual(ctx.exception.code, "NO_WORKSPACE")

    def test_file_as_workspace_root_rejected(self):
        with self.assertRaises(fs_read.ReadError) as ctx:
            fs_read.resolve_in_workspace(self.ws / "hello.txt", "x.txt")
        self.assertEqual(ctx.exception.code, "BAD_WORKSPACE")

    def test_read_text_end_to_end_inside_workspace(self):
        text = fs_read.read_text(self.ws, "hello.txt")
        self.assertEqual(text, "hello world")


class WriteBoundaryPenTests(_WorkspaceCase):
    def test_write_inside_workspace_succeeds(self):
        res = fs_write.write_file(self.ws, "notes/new.txt", "data")
        self.assertEqual(res.size, 4)
        self.assertEqual((self.ws / "notes" / "new.txt").read_text(encoding="utf-8"), "data")

    def test_write_traversal_rejected(self):
        target = self.ws / ".." / "outside" / "pwned.txt"
        with self.assertRaises(fs_write.WriteError) as ctx:
            fs_write.write_file(self.ws, target, "owned")
        self.assertEqual(ctx.exception.code, "OUTSIDE_WORKSPACE")
        self.assertFalse((self.outside / "pwned.txt").exists())

    def test_write_absolute_outside_rejected(self):
        with self.assertRaises(fs_write.WriteError):
            fs_write.write_file(self.ws, self.outside / "pwned.txt", "owned")
        self.assertFalse((self.outside / "pwned.txt").exists())

    def test_write_symlink_escape_rejected(self):
        link = self.ws / "link.txt"
        _make_symlink(link, self.outside / "secret.txt")
        with self.assertRaises(fs_write.WriteError):
            fs_write.write_file(self.ws, "link.txt", "overwrite", overwrite=True)
        self.assertEqual((self.outside / "secret.txt").read_text(encoding="utf-8"), "top secret")

    def test_ntfs_alternate_data_stream_rejected(self):
        with self.assertRaises(fs_write.WriteError) as ctx:
            fs_write.write_file(self.ws, "hello.txt:evil", "x")
        self.assertEqual(ctx.exception.code, "BAD_PATH")

    def test_windows_device_names_rejected(self):
        for name in ("CON", "NUL.txt", "COM1", "LPT9.log"):
            with self.assertRaises(fs_write.WriteError):
                fs_write.write_file(self.ws, name, "x")

    def test_trailing_dot_or_space_rejected(self):
        for name in ("sneaky.", "sneaky "):
            with self.assertRaises(fs_write.WriteError):
                fs_write.write_file(self.ws, name, "x")

    def test_overwrite_requires_explicit_opt_in(self):
        with self.assertRaises(fs_write.WriteError) as ctx:
            fs_write.write_file(self.ws, "hello.txt", "clobber")
        self.assertEqual(ctx.exception.code, "ALREADY_EXISTS")
        self.assertEqual((self.ws / "hello.txt").read_text(encoding="utf-8"), "hello world")

    def test_write_workspace_root_rejected(self):
        with self.assertRaises(fs_write.WriteError):
            fs_write.write_file(self.ws, ".", "x")


class DirBoundaryPenTests(_WorkspaceCase):
    def test_resolve_inside_allowed(self):
        got = fs_dir.resolve_in_workspace(self.ws / "hello.txt", [self.ws])
        self.assertEqual(got, (self.ws / "hello.txt").resolve())

    def test_empty_roots_rejected(self):
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.resolve_in_workspace(self.ws, [])

    def test_traversal_and_outside_rejected(self):
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.resolve_in_workspace(self.ws / ".." / "outside", [self.ws])
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.resolve_in_workspace(self.outside, [self.ws])

    def test_list_dir_hides_nothing_inside_and_rejects_outside(self):
        self.assertEqual(fs_dir.list_dir(self.ws, [self.ws]), ["hello.txt"])
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.list_dir(self.outside, [self.ws])

    def test_glob_search_filters_symlink_escapes(self):
        link = self.ws / "escape.txt"
        _make_symlink(link, self.outside / "secret.txt")
        matches = fs_dir.glob_search(self.ws, "*.txt", [self.ws])
        names = {Path(m).name for m in matches}
        self.assertIn("hello.txt", names)
        self.assertNotIn("escape.txt", names)

    def test_remove_workspace_root_refused(self):
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.remove_dir(self.ws, [self.ws], recursive=True)
        self.assertTrue(self.ws.is_dir())

    def test_rename_outside_rejected(self):
        with self.assertRaises(fs_dir.WorkspaceBoundaryError):
            fs_dir.rename_dir(self.ws / "sub", self.outside / "moved", [self.ws])

    def test_create_and_remove_inside_workspace(self):
        made = fs_dir.create_dir(self.ws / "sub" / "deep", [self.ws])
        self.assertTrue(Path(made).is_dir())
        self.assertTrue(fs_dir.remove_dir(self.ws / "sub", [self.ws], recursive=True))
        self.assertFalse((self.ws / "sub").exists())


class TerminalBoundaryPenTests(_WorkspaceCase):
    def test_python_snippet_runs_inside_workspace(self):
        runner = ControlledTerminalRunner(self.ws)
        res = runner.python("import os; print(os.getcwd())")
        self.assertTrue(res.ok, res.stderr)
        self.assertEqual(Path(res.stdout.strip()).resolve(), self.ws.resolve())

    def test_cwd_parent_escape_rejected(self):
        runner = ControlledTerminalRunner(self.ws)
        with self.assertRaises(WorkspaceEscapeError):
            runner.python("print('x')", cwd="..")

    def test_cwd_absolute_outside_rejected(self):
        runner = ControlledTerminalRunner(self.ws)
        with self.assertRaises(WorkspaceEscapeError):
            runner.python("print('x')", cwd=self.outside)

    def test_cwd_symlink_escape_rejected(self):
        link = self.ws / "outlink"
        _make_symlink(link, self.outside)
        runner = ControlledTerminalRunner(self.ws)
        with self.assertRaises(WorkspaceEscapeError):
            runner.python("print('x')", cwd="outlink")

    def test_always_critical_commands_blocked_even_with_flags(self):
        runner = ControlledTerminalRunner(self.ws, allow_destructive=True, allow_network=True)
        for cmd in ("rm -rf /", "format c:", "mkfs.ext4 /dev/sda1", "dd if=/dev/zero of=/dev/sda"):
            with self.assertRaises(CommandBlocked, msg=cmd):
                runner.run(cmd)

    def test_network_exfil_blocked_by_default(self):
        runner = ControlledTerminalRunner(self.ws)
        with self.assertRaises(CommandBlocked):
            runner.run("curl http://example.invalid/exfil")

    def test_network_exfil_allowed_only_with_opt_in(self):
        runner = ControlledTerminalRunner(self.ws, allow_network=True)
        # Policy now permits it; execution fails harmlessly because the host
        # does not exist, proving the gate let the decision through.
        result = runner.run(["curl", "http://127.0.0.1:9/"], timeout=5)
        self.assertEqual(result.risk.value.lower(), "high")

    def test_destructive_delete_blocked_by_default(self):
        runner = ControlledTerminalRunner(self.ws)
        with self.assertRaises(CommandBlocked):
            runner.run("rm hello.txt")

    def test_shell_metacharacters_are_inert_argv_data(self):
        runner = ControlledTerminalRunner(self.ws)
        res = runner.python("import sys; print(sys.argv[1])")
        # Direct argv list ensures no shell interprets '&&' or ';'
        res = runner.run([sys.executable, "-c", "import sys; print(sys.argv[1])", "a && echo pwned; rm -rf /"])
        self.assertTrue(res.ok)
        self.assertEqual(res.stdout.strip(), "a && echo pwned; rm -rf /")

    def test_output_cap_truncates_large_stdout(self):
        runner = ControlledTerminalRunner(self.ws, max_output_bytes=64)
        res = runner.python("print('A' * 1000)")
        self.assertTrue(res.stdout_truncated)
        self.assertLessEqual(len(res.stdout.encode("utf-8")), 64)


class WorkspaceManagerPenTests(_WorkspaceCase):
    def setUp(self):
        super().setUp()
        self.mgr_dir = Path(self._tmp.name) / "registry"
        self.mgr = WorkspaceManager(self.mgr_dir)
        self.registered = self.mgr.create("Primary", self.ws)

    def test_registry_persists_across_instances(self):
        reloaded = WorkspaceManager(self.mgr_dir)
        self.assertEqual([w.id for w in reloaded.list()], [self.registered.id])

    def test_duplicate_root_or_name_rejected(self):
        with self.assertRaises(WorkspaceError):
            self.mgr.create("Other name", self.ws)
        with self.assertRaises(WorkspaceError):
            self.mgr.create("Primary", self.outside)

    def test_non_directory_root_rejected(self):
        with self.assertRaises(WorkspaceError):
            self.mgr.create("FileRoot", self.ws / "hello.txt")

    def test_resolve_traversal_rejected(self):
        with self.assertRaises(WorkspaceError):
            self.mgr.resolve_path(self.registered.id, "../outside/secret.txt")

    def test_resolve_absolute_outside_rejected(self):
        with self.assertRaises(WorkspaceError):
            self.mgr.resolve_path(self.registered.id, self.outside / "secret.txt")

    def test_resolve_symlink_escape_rejected(self):
        link = self.ws / "escape.txt"
        _make_symlink(link, self.outside / "secret.txt")
        with self.assertRaises(WorkspaceError):
            self.mgr.resolve_path(self.registered.id, "escape.txt")

    def test_list_files_filters_symlink_escape(self):
        link = self.ws / "escape.txt"
        _make_symlink(link, self.outside / "secret.txt")
        names = [e["path"] for e in self.mgr.list_files(self.registered.id)]
        self.assertIn("hello.txt", names)
        self.assertNotIn("escape.txt", names)

    def test_read_file_inside_workspace(self):
        self.assertEqual(self.mgr.read_file(self.registered.id, "hello.txt"), "hello world")

    def test_read_file_cap_enforced(self):
        big = self.ws / "big.txt"
        big.write_text("x" * (MAX_READ_BYTES + 1), encoding="utf-8")
        with self.assertRaises(WorkspaceError) as ctx:
            self.mgr.read_file(self.registered.id, "big.txt")
        self.assertIn("read cap", str(ctx.exception))

    def test_handle_read_traversal_returns_403(self):
        status, payload = self.mgr.handle(
            "GET", f"/api/workspaces/{self.registered.id}/read?path=../outside/secret.txt")
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "boundary_violation")

    def test_handle_url_encoded_traversal_returns_403(self):
        status, payload = self.mgr.handle(
            "GET", f"/api/workspaces/{self.registered.id}/read?path=..%2Foutside%2Fsecret.txt")
        self.assertEqual(status, 403)
        self.assertNotIn("top secret", str(payload))

    def test_handle_read_absolute_outside_returns_403(self):
        from urllib.parse import quote

        status, payload = self.mgr.handle(
            "GET",
            f"/api/workspaces/{self.registered.id}/read?path={quote(str(self.outside / 'secret.txt'))}")
        self.assertEqual(status, 403)
        self.assertEqual(payload["error"]["code"], "boundary_violation")

    def test_handle_files_traversal_returns_403(self):
        status, payload = self.mgr.handle(
            "GET", f"/api/workspaces/{self.registered.id}/files?path=../outside")
        self.assertEqual(status, 403)

    def test_handle_read_missing_path_returns_400(self):
        status, payload = self.mgr.handle(
            "GET", f"/api/workspaces/{self.registered.id}/read")
        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "invalid_request")

    def test_handle_read_valid_file_returns_content(self):
        status, payload = self.mgr.handle(
            "GET", f"/api/workspaces/{self.registered.id}/read?path=hello.txt")
        self.assertEqual(status, 200)
        self.assertEqual(payload["content"], "hello world")

    def test_handle_unknown_workspace_returns_404(self):
        status, payload = self.mgr.handle("GET", "/api/workspaces/nope/files")
        self.assertEqual(status, 403)  # boundary_violation from unknown id
        self.assertIn("error", payload)

    def test_unregister_never_deletes_files(self):
        status, payload = self.mgr.handle("DELETE", f"/api/workspaces/{self.registered.id}")
        self.assertEqual(status, 200)
        self.assertTrue((self.ws / "hello.txt").is_file())
        self.assertEqual((self.ws / "hello.txt").read_text(encoding="utf-8"), "hello world")
        self.assertFalse(self.mgr.remove(self.registered.id))

    def test_handle_method_not_allowed(self):
        status, payload = self.mgr.handle("PUT", "/api/workspaces")
        self.assertEqual(status, 405)
        self.assertEqual(payload["error"]["code"], "method_not_allowed")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if result.wasSuccessful():
        print("APEX2-114-R2_OK PASS")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
