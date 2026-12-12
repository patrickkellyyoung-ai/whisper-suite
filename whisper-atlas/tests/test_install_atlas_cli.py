"""Tests for ATLAS-174: install_atlas_cli.py and the `atlas` command it installs."""
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import install_atlas_cli as ic  # noqa: E402
from atlas import __main__ as atlas_main  # noqa: E402

FX = ROOT / "fixtures" / "golden_llama_tiny"


def shell(cmd, cwd, bin_dir=None):
    env = dict(os.environ)
    if bin_dir:
        env["PATH"] = str(bin_dir) + os.pathsep + env["PATH"]
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=cwd, env=env,
                          timeout=60, input="")  # pipe stdin: chat deterministically exits 2


class PathLogicTests(unittest.TestCase):
    def test_add_remove_idempotent_and_case_slash_insensitive(self):
        v = r"C:\Windows;C:\Tools"
        v2 = ic.add_to_path(v, r"C:\Atlas\bin")
        self.assertEqual(v2, r"C:\Windows;C:\Tools;C:\Atlas\bin")
        for variant in (r"c:\atlas\BIN", "C:\\Atlas\\bin\\", '"C:\\Atlas\\bin"'):
            self.assertEqual(ic.add_to_path(v2, variant), v2)
        self.assertEqual(ic.remove_from_path(v2, r"c:\ATLAS\bin\ "), v)

    def test_env_vars_are_expanded_when_comparing(self):
        os.environ["ATLAS174_X"] = r"C:\Zed"
        self.assertTrue(ic.path_contains(r"%ATLAS174_X%\bin;C:\a", r"C:\Zed\bin"))

    def test_empty_segments_and_empty_entry(self):
        self.assertEqual(ic.split_path(";;C:\\a;;  ;C:\\b;"), ["C:\\a", "C:\\b"])
        self.assertFalse(ic.path_contains("C:\\a", ""))
        self.assertEqual(ic.add_to_path("", r"C:\n"), r"C:\n")
        self.assertEqual(ic.remove_from_path(r"C:\n", r"C:\n"), "")

    def test_remove_keeps_other_entries_and_order(self):
        self.assertEqual(ic.remove_from_path(r"C:\a;C:\b;C:\c", r"C:\b"), r"C:\a;C:\c")


class ShimTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="atlas174_t_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.bin = self.tmp / "my bin" / "atlas"
        self.other = self.tmp / "elsewhere"
        self.other.mkdir()

    def test_shim_content_pins_interpreter_repo_and_marker(self):
        s = ic.build_shim(r"C:\Py 3\python.exe", r"C:\repo 100%\atlas")
        self.assertIn(ic.MARKER, s)
        self.assertIn(r'"C:\Py 3\python.exe" -m atlas %*', s)
        self.assertIn("C:\\repo 100%%\\atlas", s)  # % escaped for batch
        self.assertIn("setlocal", s)
        self.assertTrue(s.startswith("@echo off\r\n"))

    def test_unquotable_paths_rejected(self):
        with self.assertRaises(ic.InstallError):
            ic.build_shim('C:\\bad"quote\\python.exe', str(ROOT))

    def test_install_then_bare_atlas_help_works_from_any_directory(self):
        store = ic.MemoryPathStore(r"C:\Windows")
        r = ic.install(self.bin, path_store=store)
        self.assertTrue(r.shim_written and r.path_changed)
        out = shell("atlas --help", self.other, self.bin)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("usage: atlas", out.stdout)
        self.assertIn("inspect", out.stdout)
        v = shell("atlas --version", self.other, self.bin)
        self.assertEqual(v.stdout.strip(), "atlas 0.1.0-alpha")
        self.assertEqual(shell("atlas", self.other, self.bin).returncode, 0)  # bare = help

    def test_installed_command_really_inspects_the_golden_models(self):
        ic.install(self.bin)
        for target, fmt in ((FX / "single_safetensors", "safetensors"), (FX / "sharded_safetensors", "safetensors"),
                            (FX / "model_f32.gguf", "gguf")):
            out = shell(f'atlas inspect "{target}" --json', self.other, self.bin)
            self.assertEqual(out.returncode, 0, out.stderr)
            rep = json.loads(out.stdout)
            self.assertEqual((rep["format"], rep["tensor_count"]), (fmt, 21))
        det = shell(f'atlas detect "{FX / "model_f32.gguf"}"', self.other, self.bin)
        self.assertEqual(det.stdout.strip(), "GGUF")

    def test_installed_command_reports_errors_with_exit_code(self):
        ic.install(self.bin)
        out = shell(f'atlas inspect "{self.other / "ghost"}"', self.other, self.bin)
        self.assertEqual(out.returncode, 1)
        self.assertIn("INVALID_MODEL", out.stderr)
        self.assertEqual(shell("atlas chat", self.other, self.bin).returncode, 2)
        self.assertNotEqual(shell("atlas nonsense", self.other, self.bin).returncode, 0)

    def test_install_is_idempotent_and_does_not_rewrite(self):
        store = ic.MemoryPathStore("")
        ic.install(self.bin, path_store=store)
        mtime = (self.bin / "atlas.cmd").stat().st_mtime_ns
        r2 = ic.install(self.bin, path_store=store)
        self.assertFalse(r2.shim_written or r2.path_changed)
        self.assertEqual(store.writes, 1)
        self.assertEqual((self.bin / "atlas.cmd").stat().st_mtime_ns, mtime)
        self.assertEqual(store.value.count(str(self.bin)), 1)

    def test_changed_interpreter_regenerates_shim(self):
        ic.install(self.bin)
        r = ic.install(self.bin, python_exe=sys.executable, repo_root=str(ROOT))
        self.assertFalse(r.shim_written)
        alt = self.tmp / "py" / "python.exe"
        alt.parent.mkdir()
        shutil.copyfile(sys.executable, alt)
        r = ic.install(self.bin, python_exe=str(alt))
        self.assertTrue(r.shim_written)
        self.assertIn(str(alt), (self.bin / "atlas.cmd").read_text())

    def test_foreign_atlas_cmd_is_protected(self):
        self.bin.mkdir(parents=True)
        foreign = self.bin / "atlas.cmd"
        foreign.write_bytes(b"@echo someone else's tool\r\n")
        with self.assertRaises(ic.InstallError):
            ic.install(self.bin)
        with self.assertRaises(ic.InstallError):
            ic.uninstall(self.bin)
        self.assertEqual(foreign.read_bytes(), b"@echo someone else's tool\r\n")
        ic.install(self.bin, force=True)
        self.assertTrue(ic.is_our_shim(foreign))

    def test_dry_run_changes_nothing(self):
        store = ic.MemoryPathStore("C:\\a")
        r = ic.install(self.bin, path_store=store, dry_run=True)
        self.assertTrue(r.dry_run and r.shim_written and r.path_changed)
        self.assertFalse(self.bin.exists())
        self.assertEqual((store.value, store.writes), ("C:\\a", 0))
        ic.install(self.bin, path_store=store)
        before = store.value
        ic.uninstall(self.bin, path_store=store, dry_run=True)
        self.assertTrue((self.bin / "atlas.cmd").exists())
        self.assertEqual(store.value, before)

    def test_uninstall_restores_path_and_keeps_nonempty_folder(self):
        store = ic.MemoryPathStore(r"C:\Windows;C:\Tools")
        ic.install(self.bin, path_store=store)
        (self.bin / "keep.txt").write_text("user file")
        ic.uninstall(self.bin, path_store=store)
        self.assertEqual(store.value, r"C:\Windows;C:\Tools")
        self.assertFalse((self.bin / "atlas.cmd").exists())
        self.assertTrue((self.bin / "keep.txt").exists())
        again = ic.uninstall(self.bin, path_store=store)  # nothing left: still fine
        self.assertIn("no shim to remove", again.actions)

    def test_uninstall_removes_empty_folder(self):
        ic.install(self.bin)
        ic.uninstall(self.bin)
        self.assertFalse(self.bin.exists())

    def test_install_refuses_bad_repo_or_interpreter(self):
        with self.assertRaises(ic.InstallError):
            ic.install(self.bin, repo_root=str(self.tmp))
        with self.assertRaises(ic.InstallError):
            ic.install(self.bin, python_exe=str(self.tmp / "nope.exe"))
        self.assertFalse(self.bin.exists())

    def test_no_tmp_file_left_behind(self):
        ic.install(self.bin)
        self.assertEqual(sorted(p.name for p in self.bin.iterdir()), ["atlas.cmd"])


@unittest.skipUnless(sys.platform == "win32", "registry store is Windows only")
class RegistryStoreTests(unittest.TestCase):
    """Real winreg against a throwaway HKCU\\Environment value; the real Path is never read or written."""

    def setUp(self):
        self.name = "ATLAS174_TEST_" + uuid.uuid4().hex[:8]
        self.store = ic.RegistryPathStore(self.name, broadcast=False)
        self.addCleanup(self.store.delete)
        import winreg
        self.w = winreg

    def raw(self):
        with self.w.OpenKey(self.w.HKEY_CURRENT_USER, "Environment") as k:
            return self.w.QueryValueEx(k, self.name)

    def test_missing_value_reads_empty_then_roundtrips_as_expand_sz(self):
        self.assertEqual(self.store.get(), "")
        self.store.set(r"C:\one;%USERPROFILE%\two")
        value, typ = self.raw()
        self.assertEqual(value, r"C:\one;%USERPROFILE%\two")
        self.assertEqual(typ, self.w.REG_EXPAND_SZ)
        self.assertEqual(self.store.get(), value)

    def test_existing_reg_sz_type_is_preserved(self):
        with self.w.OpenKey(self.w.HKEY_CURRENT_USER, "Environment", 0, self.w.KEY_SET_VALUE) as k:
            self.w.SetValueEx(k, self.name, 0, self.w.REG_SZ, r"C:\plain")
        self.store.set(r"C:\plain;C:\more")
        self.assertEqual(self.raw()[1], self.w.REG_SZ)

    def test_unexpected_type_aborts_instead_of_overwriting(self):
        with self.w.OpenKey(self.w.HKEY_CURRENT_USER, "Environment", 0, self.w.KEY_SET_VALUE) as k:
            self.w.SetValueEx(k, self.name, 0, self.w.REG_DWORD, 7)
        with self.assertRaises(ic.InstallError):
            self.store.get()
        self.assertEqual(self.raw()[0], 7)

    def test_install_and_uninstall_through_the_registry_store(self):
        tmp = Path(tempfile.mkdtemp(prefix="atlas174_reg_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        bin_dir = tmp / "bin"
        self.store.set(r"C:\keep")
        ic.install(bin_dir, path_store=self.store)
        self.assertEqual(self.raw()[0], rf"C:\keep;{bin_dir}")
        ic.install(bin_dir, path_store=self.store)
        self.assertEqual(self.raw()[0].count(str(bin_dir)), 1)
        ic.uninstall(bin_dir, path_store=self.store)
        self.assertEqual(self.raw()[0], r"C:\keep")

    def test_status_and_cli_flags_never_touch_real_path_in_tests(self):
        real = ic.RegistryPathStore("Path", broadcast=False).get()
        tmp = Path(tempfile.mkdtemp(prefix="atlas174_cli_"))
        self.addCleanup(shutil.rmtree, tmp, True)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(ic.main(["--install", "--no-path", "--dir", str(tmp / "b")]), 0)
            self.assertEqual(ic.main(["--status", "--no-path", "--dir", str(tmp / "b")]), 0)
            self.assertEqual(ic.main(["--uninstall", "--no-path", "--dir", str(tmp / "b")]), 0)
        self.assertIn("installed (ours)", out.getvalue())
        self.assertEqual(ic.RegistryPathStore("Path", broadcast=False).get(), real)


class AtlasMainTests(unittest.TestCase):
    def run_main(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = atlas_main.main(list(argv))
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue()

    def test_help_version_and_no_args(self):
        rc, out, _ = self.run_main()
        self.assertEqual(rc, 0)
        self.assertIn("usage: atlas", out)
        rc, out, _ = self.run_main("--version")
        self.assertEqual((rc, out.strip()), (0, "atlas 0.1.0-alpha"))

    def test_inspect_text_output(self):
        rc, out, _ = self.run_main("inspect", str(FX / "sharded_safetensors"))
        self.assertEqual(rc, 0)
        self.assertIn("tensors     : 21", out)
        self.assertIn("F32 x21", out)

    def test_error_goes_to_stderr_with_code_1(self):
        rc, out, err = self.run_main("inspect", str(FX / "corrupt" / "bad_magic.gguf"))
        self.assertEqual((rc, out), (1, ""))
        self.assertIn("atlas:", err)


class SelfTest(unittest.TestCase):
    def test_script_selftest_prints_token(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "install_atlas_cli.py")],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(ic.PASS_TOKEN, r.stdout)


if __name__ == "__main__":
    unittest.main()
