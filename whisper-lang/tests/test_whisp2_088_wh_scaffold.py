"""Tests for the `wh new --ticket` project scaffolder (WHISP2-088)."""

import hashlib
import json
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.swarm_sdk import agora_wh_runner as ar  # noqa: E402
from whisper_lang.swarm_sdk import wh_scaffold as sc  # noqa: E402


class NamingTests(unittest.TestCase):
    def test_normalize_ticket_and_pass_token(self):
        self.assertEqual(sc.normalize_ticket(" whisp2-088-r2 "), "WHISP2-088-R2")
        self.assertEqual(sc.pass_token("WHISP2-088-R2"), "WHISP2_088_R2_OK")
        self.assertEqual(sc.pass_token("REALM-033"), "REALM_033_OK")
        self.assertEqual(sc.pass_token("ATLAS3-137-R2"), "ATLAS3_137_R2_OK")
        self.assertEqual(sc.slugify_ticket("WHISP2-088-R2"), "whisp2_088_r2")
        self.assertEqual(sc.slugify_ticket("REALM-033"), "realm_033")

    def test_invalid_tickets_rejected(self):
        for bad in ("", "   ", "abc", "WHISP-ABC", "../evil-1", "A-1/../x",
                    "WHISP2-088-R2 extra", "-12", "123", "WHISP 2-088", None, 7):
            with self.assertRaises(sc.ScaffoldError, msg=repr(bad)):
                sc.normalize_ticket(bad)

    def test_project_name_validation(self):
        self.assertEqual(sc.project_name("WHISP2-088-R2"), "whisp2_088_r2")
        self.assertEqual(sc.project_name("WHISP2-088-R2", "my_proj"),
                         "my_proj")
        self.assertEqual(sc.project_name("WHISP2-088-R2", "Proj-2"), "Proj-2")
        for bad in ("", "../evil", "a/b", "has space", "-starts-dash", "1abc", "a\\b"):
            with self.assertRaises(sc.ScaffoldError, msg=repr(bad)):
                sc.project_name("WHISP2-088-R2", bad)


class ScaffoldTests(unittest.TestCase):
    def test_scaffold_creates_expected_project_files(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "WHISP2-088-R2")
            self.assertEqual(res.ticket, "WHISP2-088-R2")
            self.assertEqual(res.token, "WHISP2_088_R2_OK")
            self.assertFalse(res.dry_run)
            pdir = Path(res.project_dir)
            self.assertEqual(pdir, (Path(td) / "whisp2_088_r2").resolve())
            self.assertTrue(pdir.is_dir())
            rels = {f["relative"] for f in res.files}
            self.assertEqual(rels, {"whisper.toml", "README.md", "src/main.wh",
                                    "tests/test_whisp2_088_r2.wh", "ticket.json"})
            for entry in res.files:
                p = Path(entry["path"])
                self.assertTrue(p.is_file(), entry["relative"])
                data = p.read_bytes()
                self.assertEqual(entry["bytes"], len(data))
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())

    def test_generated_manifest_readme_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "WHISP2-088-R2")
            pdir = Path(res.project_dir)
            manifest = tomllib.loads((pdir / "whisper.toml").read_text(encoding="utf-8"))
            self.assertEqual(manifest["package"]["name"], "whisp2_088_r2")
            self.assertEqual(manifest["package"]["version"], "0.1.0")
            self.assertEqual(manifest["package"]["ticket"], "WHISP2-088-R2")
            self.assertEqual(manifest["package"]["pass_token"], "WHISP2_088_R2_OK")
            self.assertEqual(manifest["test"]["entry"], "tests/test_whisp2_088_r2.wh")
            self.assertEqual(manifest["swarm"]["runner"], "agora_wh_runner")

            readme = (pdir / "README.md").read_text(encoding="utf-8")
            self.assertIn("WHISP2-088-R2", readme)
            self.assertIn("WHISP2_088_R2_OK", readme)
            self.assertIn("tests/test_whisp2_088_r2.wh", readme)

            meta = json.loads((pdir / "ticket.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["ticket"], "WHISP2-088-R2")
            self.assertEqual(meta["pass_token"], "WHISP2_088_R2_OK")
            self.assertEqual(meta["entry"], "tests/test_whisp2_088_r2.wh")
            for rel, digest in meta["files"].items():
                disk = hashlib.sha256((pdir / rel).read_bytes()).hexdigest()
                self.assertEqual(digest, disk, rel)
            # ticket.json must be the last file and include all other digests.
            self.assertNotIn("ticket.json", meta["files"])

    def test_generated_wh_files_run_and_pass_on_native_adapter(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "WHISP2-088-R2")
            pdir = Path(res.project_dir)
            for rel, expect_token in (
                ("src/main.wh", "WHISP2_088_R2_OK"),
                ("tests/test_whisp2_088_r2.wh", "WHISP2_088_R2_OK"),
            ):
                out = ar.run_wh_test(pdir / rel)
                self.assertTrue(out.passed, (rel, out.error, out.output))
                self.assertEqual(out.token, expect_token)
                self.assertTrue(out.token_present)
                self.assertIn(expect_token, out.output)

    def test_existing_non_empty_directory_requires_force(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "WHISP2-088-R2")
            pdir = Path(res.project_dir)
            readme = pdir / "README.md"
            readme.write_text("custom edit", encoding="utf-8")
            with self.assertRaises(sc.ScaffoldError) as cm:
                sc.scaffold_project(td, "WHISP2-088-R2")
            self.assertIn("not empty", str(cm.exception))
            self.assertEqual(readme.read_text(encoding="utf-8"), "custom edit")
            # --force restores the generated content.
            res2 = sc.scaffold_project(td, "WHISP2-088-R2", force=True)
            self.assertIn("WHISP2-088-R2", readme.read_text(encoding="utf-8"))
            self.assertEqual(res2.token, "WHISP2_088_R2_OK")

    def test_empty_existing_directory_is_allowed(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "whisp2_099_r2").mkdir()
            res = sc.scaffold_project(td, "WHISP2-099-R2")
            self.assertTrue((Path(res.project_dir) / "whisper.toml").is_file())

    def test_target_path_is_file_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "whisp2_088_r2").write_text("x", encoding="utf-8")
            with self.assertRaises(sc.ScaffoldError) as cm:
                sc.scaffold_project(td, "WHISP2-088-R2")
            self.assertIn("not a directory", str(cm.exception))
            root_file = Path(td) / "rootfile"
            root_file.write_text("x", encoding="utf-8")
            with self.assertRaises(sc.ScaffoldError):
                sc.scaffold_project(root_file, "WHISP2-088-R2")

    def test_invalid_ticket_creates_nothing(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(sc.ScaffoldError):
                sc.scaffold_project(td, "../evil-1")
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_custom_name_and_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "REALM-033", name="my_swarm_tool",
                                      dry_run=True)
            self.assertTrue(res.dry_run)
            self.assertTrue(res.as_dict()["dry_run"])
            self.assertFalse(Path(res.project_dir).exists())
            self.assertEqual(list(Path(td).iterdir()), [])
            self.assertTrue(all(e["sha256"] for e in res.files))
            self.assertEqual(res.token, "REALM_033_OK")

            real = sc.scaffold_project(td, "REALM-033", name="my_swarm_tool")
            self.assertTrue(Path(real.project_dir).is_dir())
            self.assertEqual(Path(real.project_dir).name, "my_swarm_tool")
            readme = (Path(real.project_dir) / "README.md").read_text(encoding="utf-8")
            self.assertIn("REALM-033", readme)
            self.assertIn("my_swarm_tool", readme)

    def test_result_json_serializable(self):
        with tempfile.TemporaryDirectory() as td:
            res = sc.scaffold_project(td, "WHISP2-088-R2")
            data = json.loads(json.dumps(res.as_dict()))
            self.assertEqual(data["ticket"], res.ticket)
            self.assertEqual(len(data["files"]), len(res.files))
            self.assertEqual(len(res.file_paths), len(res.files))


class CliTests(unittest.TestCase):
    def test_cli_json_creation_and_duplicate_error(self):
        with tempfile.TemporaryDirectory() as td:
            buf = StringIO()
            with redirect_stdout(buf):
                rc = sc.main(["--json", "--dir", td, "WHISP2-088-R2"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["ticket"], "WHISP2-088-R2")
            self.assertEqual(payload["token"], "WHISP2_088_R2_OK")
            self.assertTrue(Path(payload["project_dir"]).is_dir())

            err = StringIO()
            with redirect_stderr(err):
                rc = sc.main(["--dir", td, "WHISP2-088-R2"])
            self.assertEqual(rc, 1)
            self.assertIn("not empty", err.getvalue())

            buf = StringIO()
            with redirect_stdout(buf):
                rc = sc.main(["--json", "--dir", td, "--force", "--ticket",
                              "WHISP2-088-R2"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue())["ticket"], "WHISP2-088-R2")

    def test_cli_text_and_dry_run_and_usage_errors(self):
        with tempfile.TemporaryDirectory() as td:
            buf = StringIO()
            with redirect_stdout(buf):
                rc = sc.main(["--dir", td, "--dry-run", "WHISP2-088-R2"])
            self.assertEqual(rc, 0)
            text = buf.getvalue()
            self.assertIn("would create", text)
            self.assertIn("whisper.toml", text)
            self.assertEqual(list(Path(td).iterdir()), [])

            err = StringIO()
            with redirect_stderr(err):
                rc = sc.main(["--dir", td])
            self.assertEqual(rc, 2)
            self.assertIn("ticket id is required", err.getvalue())

            err = StringIO()
            with redirect_stderr(err):
                rc = sc.main(["--dir", td, "not_a_ticket"])
            self.assertEqual(rc, 1)
            self.assertIn("invalid ticket", err.getvalue())

    def test_module_token(self):
        self.assertEqual(sc.PASS_TOKEN, "WHISP2_088_OK")


if __name__ == "__main__":
    unittest.main()
