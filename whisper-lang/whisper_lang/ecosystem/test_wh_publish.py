"""Tests for the `wh publish` packager: deterministic tarball, checksum and signature (WHISP2-126)."""
import gzip
import io
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import wh_publish as P  # noqa: E402

MANIFEST_OK = '[package]\nname = "demo-lib"\nversion = "1.2.3"\n'


def _project(root: Path, manifest=MANIFEST_OK) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / P.MANIFEST).write_text(manifest, encoding="utf-8")
    (root / "src" / "main.wh").write_text("fn main():\n    return true\n", encoding="utf-8")
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    return root


class ManifestTests(unittest.TestCase):
    def test_reads_name_and_version(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            meta = P.read_manifest(_project(Path(d) / "p"))
            self.assertEqual(meta, {"name": "demo-lib", "version": "1.2.3"})

    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            with self.assertRaises(P.PublishError):
                P.read_manifest(d)

    def test_bad_toml(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            with self.assertRaises(P.PublishError):
                P.read_manifest(_project(Path(d) / "p", manifest="[package\nname ="))

    def test_name_must_be_lowercase_identifier(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            with self.assertRaises(P.PublishError):
                P.read_manifest(_project(Path(d) / "p", '[package]\nname = "Demo Lib"\nversion = "1.0.0"\n'))

    def test_version_must_be_semver_triplet(self):
        for bad in ("1.0", "v1.0.0", "1.0.0-rc1"):
            with self.subTest(version=bad):
                with tempfile.TemporaryDirectory(prefix="whpub_") as d:
                    m = f'[package]\nname = "demo"\nversion = "{bad}"\n'
                    with self.assertRaises(P.PublishError):
                        P.read_manifest(_project(Path(d) / "p", m))


class ArchiveTests(unittest.TestCase):
    def test_archive_contains_the_package_under_name_version(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            src = _project(Path(d) / "p")
            data = P.build_archive(src, Path(d) / "out" / "demo-lib-1.2.3.tar.gz")
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                names = tar.getnames()
            self.assertIn("demo-lib-1.2.3/src/main.wh", names)
            self.assertIn("demo-lib-1.2.3/whisper.toml", names)

    def test_same_source_gives_byte_identical_archives(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            src = _project(Path(d) / "p")
            a = P.build_archive(src, Path(d) / "a.tar.gz")
            b = P.build_archive(src, Path(d) / "b.tar.gz")
            self.assertEqual(P.sha256_hex(a), P.sha256_hex(b))

    def test_archive_metadata_is_normalised(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            src = _project(Path(d) / "p")
            data = P.build_archive(src, Path(d) / "x.tar.gz")
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                for m in tar.getmembers():
                    self.assertEqual(m.mtime, 0)
                    self.assertEqual((m.uid, m.gid), (0, 0))
                    self.assertEqual(m.uname, "")

    def test_hidden_files_are_excluded(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            src = _project(Path(d) / "p")
            (src / ".env").write_text("SECRET=1", encoding="utf-8")
            data = P.build_archive(src, Path(d) / "x.tar.gz")
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                self.assertFalse(any(".env" in n for n in tar.getnames()))

    def test_content_change_changes_the_digest(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            src = _project(Path(d) / "p")
            before = P.sha256_hex(P.build_archive(src, Path(d) / "a.tar.gz"))
            (src / "src" / "main.wh").write_text("fn main():\n    return false\n", encoding="utf-8")
            after = P.sha256_hex(P.build_archive(src, Path(d) / "b.tar.gz"))
            self.assertNotEqual(before, after)


class PublishVerifyTests(unittest.TestCase):
    def _publish(self, d: Path):
        src = _project(d / "p")
        P.generate_key(d / "key.bin")
        return P.publish(src, d / "dist", d / "key.bin")

    def test_publish_writes_archive_checksum_and_signature(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            self.assertTrue(Path(info["archive"]).is_file())
            sha_line = Path(info["sha256_file"]).read_text(encoding="utf-8")
            self.assertEqual(sha_line.split()[0], info["sha256"])
            self.assertIn("demo-lib-1.2.3.tar.gz", sha_line)
            sig = json.loads(Path(info["sig_file"]).read_text(encoding="utf-8"))
            self.assertEqual(sig["algorithm"], "ed25519")
            self.assertEqual(sig["sha256"], info["sha256"])

    def test_verify_accepts_a_genuine_package(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            self.assertTrue(P.verify(info["archive"], info["sha256_file"], info["sig_file"]))
            self.assertTrue(P.verify(info["archive"], info["sha256_file"], info["sig_file"],
                                     expected_public_key=info["public_key"]))

    def test_tampered_archive_fails_checksum(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            Path(info["archive"]).write_bytes(Path(info["archive"]).read_bytes() + b"\0")
            with self.assertRaises(P.PublishError):
                P.verify(info["archive"], info["sha256_file"], info["sig_file"])

    def test_forged_checksum_still_fails_signature(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            tampered = Path(d) / "evil.tar.gz"
            tampered.write_bytes(Path(info["archive"]).read_bytes() + b"x")
            forged_sha = Path(d) / "evil.sha256"
            forged_sha.write_text(f"{P.sha256_hex(tampered.read_bytes())}  evil.tar.gz\n", encoding="utf-8")
            with self.assertRaises(P.PublishError):
                P.verify(tampered, forged_sha, info["sig_file"])

    def test_signature_from_another_key_is_rejected_when_key_pinned(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            other = Path(d) / "other.bin"
            P.generate_key(other)
            other_pub = P._load_key(other).public_key().public_bytes(
                P.serialization.Encoding.Raw, P.serialization.PublicFormat.Raw).hex()
            with self.assertRaises(P.PublishError):
                P.verify(info["archive"], info["sha256_file"], info["sig_file"],
                         expected_public_key=other_pub)

    def test_corrupted_signature_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            sig = json.loads(Path(info["sig_file"]).read_text(encoding="utf-8"))
            sig["signature"] = "00" * 64
            Path(info["sig_file"]).write_text(json.dumps(sig), encoding="utf-8")
            with self.assertRaises(P.PublishError):
                P.verify(info["archive"], info["sha256_file"], info["sig_file"])

    def test_unsupported_algorithm_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            info = self._publish(Path(d))
            sig = json.loads(Path(info["sig_file"]).read_text(encoding="utf-8"))
            sig["algorithm"] = "rsa"
            Path(info["sig_file"]).write_text(json.dumps(sig), encoding="utf-8")
            with self.assertRaises(P.PublishError):
                P.verify(info["archive"], info["sha256_file"], info["sig_file"])

    def test_key_file_must_be_32_bytes(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            _project(Path(d) / "p")
            (Path(d) / "short.bin").write_bytes(b"short")
            with self.assertRaises(P.PublishError):
                P.publish(Path(d) / "p", Path(d) / "dist", Path(d) / "short.bin")

    def test_generate_key_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            P.generate_key(Path(d) / "k.bin")
            with self.assertRaises(P.PublishError):
                P.generate_key(Path(d) / "k.bin")

    def test_invalid_manifest_stops_publish_before_writing(self):
        with tempfile.TemporaryDirectory(prefix="whpub_") as d:
            _project(Path(d) / "p", manifest='[package]\nname = "x"\nversion = "bad"\n')
            P.generate_key(Path(d) / "k.bin")
            with self.assertRaises(P.PublishError):
                P.publish(Path(d) / "p", Path(d) / "dist", Path(d) / "k.bin")
            self.assertFalse((Path(d) / "dist").exists())


def main() -> int:
    import unittest as ut
    suite = ut.TestSuite()
    for case in (ManifestTests, ArchiveTests, PublishVerifyTests):
        suite.addTests(ut.defaultTestLoader.loadTestsFromTestCase(case))
    result = ut.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful() and not result.skipped:
        print("WH_PUBLISH_TESTS_OK: deterministic archive, checksum and signature verified")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
