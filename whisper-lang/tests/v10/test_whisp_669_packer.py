"""WHISP-669: package zip builder & manifest validator.

Builds real package trees in a temp directory and checks archive
contents, exclusions, byte-for-byte determinism, embedded integrity
manifests, tamper detection (missing/extra/modified), manifest
validation failures and the CLI.

Run: python tests/v10/test_whisp_669_packer.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.pkg.packer import (  # noqa: E402
    DEFAULT_EXCLUDES,
    PACK_MANIFEST_NAME,
    PackError,
    build_package,
    collect_files,
    inspect_package,
    verify_package,
)
from whisper_lang.pkg.packer import main as packer_main  # noqa: E402

MANIFEST = """[package]
name = "demo-app"
version = "1.2.3"
entry = "src/main.wh"
kind = "console"

[dependencies]
lib = "^1.0.0"
"""


def make_package(root: Path) -> Path:
    (root / "src").mkdir(parents=True, exist_ok=True)
    (root / "whisper.toml").write_text(MANIFEST, encoding="utf-8")
    (root / "src" / "main.wh").write_text("print(\"hello\")\n", encoding="utf-8")
    (root / "src" / "util.wh").write_text("def helper():\n    return 1\n", encoding="utf-8")
    (root / "README.md").write_text("# demo\n", encoding="utf-8")
    (root / "assets").mkdir(exist_ok=True)
    (root / "assets" / "logo.txt").write_text("logo", encoding="utf-8")
    # Junk that must never be packed.
    (root / "__pycache__").mkdir(exist_ok=True)
    (root / "__pycache__" / "main.pyc").write_bytes(b"\x00junk")
    (root / "src" / "stale.pyc").write_bytes(b"\x00junk")
    (root / ".git").mkdir(exist_ok=True)
    (root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (root / "editor.swp").write_bytes(b"swap")
    return root


def test_build_packs_sources_and_excludes_junk():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        result = build_package(root)
        assert result.path.is_file()
        assert result.path.name == "demo-app-1.2.3.zip"
        assert result.files == ("README.md", "assets/logo.txt", "src/main.wh",
                               "src/util.wh", "whisper.toml")
        with zipfile.ZipFile(result.path) as archive:
            names = sorted(archive.namelist())
        assert PACK_MANIFEST_NAME in names
        assert "whisper.toml" in names
        assert not any(name.endswith(".pyc") for name in names)
        assert not any(name.startswith(".git/") for name in names)
        assert "__pycache__" not in " ".join(names)
        assert "editor.swp" not in names
        assert result.size == result.path.stat().st_size
        assert len(result.sha256) == 64


def test_build_is_byte_for_byte_deterministic():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        first = build_package(root, Path(tmp) / "a.zip")
        second = build_package(root, Path(tmp) / "b.zip")
        assert first.sha256 == second.sha256
        assert (Path(tmp) / "a.zip").read_bytes() == (Path(tmp) / "b.zip").read_bytes()
        # Rebuilding over the existing output (via the atomic .tmp path) is stable too.
        third = build_package(root, Path(tmp) / "a.zip")
        assert third.sha256 == first.sha256


def test_embedded_pack_manifest_records_hashes():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        result = build_package(root, Path(tmp) / "out.zip")
        with zipfile.ZipFile(result.path) as archive:
            payload = json.loads(archive.read(PACK_MANIFEST_NAME))
        assert payload["pack_format"] == 1
        assert payload["package"]["name"] == "demo-app"
        assert payload["package"]["version"] == "1.2.3"
        sizes = {record["path"]: record["size"] for record in payload["files"]}
        assert sizes["src/main.wh"] == (root / "src" / "main.wh").stat().st_size
        assert all(len(record["sha256"]) == 64 for record in payload["files"])


def test_inspect_clean_package():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        result = build_package(root, Path(tmp) / "out.zip")
        inspection = inspect_package(result.path)
        assert inspection.ok
        assert inspection.package["entry"] == "src/main.wh"
        assert inspection.missing == inspection.extra == inspection.modified == ()
        assert "OK" in inspection.format_text()
        assert verify_package(result.path)
        data = inspection.to_dict()
        assert data["ok"] is True and data["package"]["name"] == "demo-app"


def test_inspect_detects_modified_file():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        original = build_package(root, Path(tmp) / "orig.zip")
        tampered = Path(tmp) / "tampered.zip"
        with zipfile.ZipFile(original.path) as src, \
                zipfile.ZipFile(tampered, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                data = src.read(info.filename)
                if info.filename == "src/util.wh":
                    data = b"def helper():\n    return 999\n"
                dst.writestr(info, data)
        inspection = inspect_package(tampered)
        assert not inspection.ok
        assert inspection.modified == ("src/util.wh",)
        assert not verify_package(tampered)


def test_inspect_detects_extra_and_missing_files():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        original = build_package(root, Path(tmp) / "orig.zip")
        extra = Path(tmp) / "extra.zip"
        with zipfile.ZipFile(original.path) as src, \
                zipfile.ZipFile(extra, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                dst.writestr(info, src.read(info.filename))
            dst.writestr("src/backdoor.wh", "evil()")
        extra_report = inspect_package(extra)
        assert extra_report.extra == ("src/backdoor.wh",)

        missing = Path(tmp) / "missing.zip"
        with zipfile.ZipFile(original.path) as src, \
                zipfile.ZipFile(missing, "w", zipfile.ZIP_DEFLATED) as dst:
            for info in src.infolist():
                if info.filename == "README.md":
                    continue
                dst.writestr(info, src.read(info.filename))
        missing_report = inspect_package(missing)
        assert missing_report.missing == ("README.md",)
        assert not missing_report.ok


def test_archive_without_manifest_is_reported():
    with tempfile.TemporaryDirectory() as tmp:
        plain = Path(tmp) / "plain.zip"
        with zipfile.ZipFile(plain, "w") as archive:
            archive.writestr("src/main.wh", "print(1)")
        inspection = inspect_package(plain)
        assert not inspection.ok
        assert any(PACK_MANIFEST_NAME in problem for problem in inspection.problems)


def test_unsafe_archive_members_are_flagged():
    with tempfile.TemporaryDirectory() as tmp:
        evil = Path(tmp) / "evil.zip"
        with zipfile.ZipFile(evil, "w") as archive:
            archive.writestr("../escape.wh", "x")
            archive.writestr(PACK_MANIFEST_NAME, json.dumps({
                "pack_format": 1, "package": {"name": "x", "version": "1.0.0",
                                              "entry": "main.wh"}, "files": []}))
        inspection = inspect_package(evil)
        assert not inspection.ok
        assert any("unsafe archive path" in problem for problem in inspection.problems)


def test_manifest_validation_failures():
    with tempfile.TemporaryDirectory() as tmp:
        cases = {
            "no manifest": lambda root: (root / "whisper.toml").unlink(),
            "bad version": lambda root: (root / "whisper.toml").write_text(
                MANIFEST.replace('version = "1.2.3"', 'version = "1.2"'), encoding="utf-8"),
            "bad name": lambda root: (root / "whisper.toml").write_text(
                MANIFEST.replace('name = "demo-app"', 'name = "Demo App"'), encoding="utf-8"),
            "non-wh entry": lambda root: (root / "whisper.toml").write_text(
                MANIFEST.replace('entry = "src/main.wh"', 'entry = "src/main.py"'),
                encoding="utf-8"),
            "missing entry": lambda root: (root / "src" / "main.wh").unlink(),
            "entry escapes": lambda root: (root / "whisper.toml").write_text(
                MANIFEST.replace('entry = "src/main.wh"', 'entry = "../main.wh"'),
                encoding="utf-8"),
            "bad dependency": lambda root: (root / "whisper.toml").write_text(
                MANIFEST.replace('lib = "^1.0.0"', 'lib = "not-a-range"'), encoding="utf-8"),
        }
        for label, mutate in cases.items():
            root = make_package(Path(tmp) / label.replace(" ", "-"))
            mutate(root)
            try:
                build_package(root, Path(tmp) / f"{label}.zip")
            except PackError:
                continue
            raise AssertionError(f"packed invalid package: {label}")


def test_collect_files_filters():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        everything = [rel for rel, _ in collect_files(
            root, exclude=(".git", "__pycache__", "*.pyc", "*.swp"))]
        assert "src/main.wh" in everything
        assert "README.md" in everything
        only_wh = [rel for rel, _ in collect_files(root, include=("*.wh",))]
        assert only_wh == ["src/main.wh", "src/util.wh"]
        custom = [rel for rel, _ in collect_files(root, exclude=DEFAULT_EXCLUDES + ("*.md",))]
        assert not any(rel.endswith(".md") for rel in custom)


def test_store_compression_round_trips():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        stored = build_package(root, Path(tmp) / "stored.zip", compress=False)
        inspection = inspect_package(stored.path)
        assert inspection.ok
        with zipfile.ZipFile(stored.path) as archive:
            assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())


def test_output_path_variants():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        out_dir = Path(tmp) / "artifacts"
        out_dir.mkdir()
        result = build_package(root, out_dir)
        assert result.path == out_dir / "demo-app-1.2.3.zip"
        named = build_package(root, Path(tmp) / "custom-name.zip")
        assert named.path.name == "custom-name.zip"
        assert named.manifest.name == "demo-app"
        # No leftover .tmp staging files.
        assert not list(Path(tmp).rglob("*.tmp"))


def test_symlink_out_of_tree_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        secret = Path(tmp) / "secret.txt"
        secret.write_text("secret", encoding="utf-8")
        link = root / "leak.txt"
        try:
            link.symlink_to(secret)
        except (OSError, NotImplementedError):
            return
        try:
            build_package(root, Path(tmp) / "leak.zip")
        except PackError as exc:
            assert "symlink" in str(exc)
        else:
            raise AssertionError("followed a symlink out of the package root")


def test_cli_success_and_failures():
    with tempfile.TemporaryDirectory() as tmp:
        root = make_package(Path(tmp) / "pkg")
        out = Path(tmp) / "cli.zip"
        assert packer_main([str(root), "-o", str(out), "--json"]) == 0
        assert out.is_file()
        payload = inspect_package(out)
        assert payload.ok
        empty = Path(tmp) / "empty"
        empty.mkdir()
        assert packer_main([str(empty), "-o", str(Path(tmp) / "x.zip")]) == 2
        missing = Path(tmp) / "does-not-exist"
        assert packer_main([str(missing)]) == 2


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for test in tests:
        test()
        print(f"  ok {test.__name__}")
    print(f"WHISP-669 PASS: package packer & manifest validator ({len(tests)} tests)")
    print("WHISP669_PACKER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
