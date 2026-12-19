"""WHISP-709: acceptance tests for ``scripts/install_whisper.sh``.

Each case runs the real installer under bash against a throwaway prefix, so the
suite exercises the actual install/verify/uninstall flows: copied package tree,
generated launcher, manifest hashes, drift refusal and cleanup. ``--platform``
is passed explicitly so the POSIX flow is testable on any host, while a separate
case covers real ``uname`` detection.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "install_whisper.sh"
PASS_TOKEN = "WHISP-709 PASS"

BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required to run the installer")


def run_installer(*args: str, prefix: Path | None = None, cwd: Path | None = None):
    cmd = [BASH, str(SCRIPT), *args]
    if prefix is not None:
        cmd += ["--prefix", str(prefix), "--python", sys.executable]
    env = {k: v for k, v in os.environ.items()
           if k not in ("WHISPER_PREFIX", "WHISPER_PYTHON")}
    return subprocess.run(cmd, cwd=str(cwd or ROOT), env=env,
                          capture_output=True, text=True)


def install(prefix: Path):
    result = run_installer("--install", "--platform", "linux", prefix=prefix)
    assert result.returncode == 0, result.stderr
    return result


def expected_version() -> str:
    init = (ROOT / "whisper_lang" / "__init__.py").read_text(encoding="utf-8")
    for line in init.splitlines():
        if line.startswith("__version__"):
            return line.split('"')[1]
    raise AssertionError("no __version__ in whisper_lang/__init__.py")


# --------------------------------------------------------------------------- #
# CLI surface
# --------------------------------------------------------------------------- #


def test_script_exists_and_is_wired_to_the_source_tree() -> None:
    assert SCRIPT.is_file()
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash")
    assert "WHISP-709" in text
    assert "install_whisper: OK (install)" in text


def test_help_and_version() -> None:
    help_result = run_installer("--help")
    assert help_result.returncode == 0
    for token in ("usage:", "--install", "--dry-run", "--verify-only",
                  "--uninstall", "--prefix", "--json"):
        assert token in help_result.stdout

    version_result = run_installer("--version")
    assert version_result.returncode == 0
    assert version_result.stdout.startswith("install_whisper ")


def test_unknown_argument_is_a_usage_error() -> None:
    result = run_installer("--bogus-flag")
    assert result.returncode == 2
    assert "unknown argument" in result.stderr


def test_unsupported_platform_is_rejected() -> None:
    result = run_installer("--platform", "plan9", prefix=Path("/tmp/never-used"))
    assert result.returncode == 2
    assert "unsupported platform" in result.stderr


def test_platform_auto_matches_the_host() -> None:
    result = run_installer("--dry-run")
    system = platform.system()
    if system in ("Linux", "Darwin"):
        assert result.returncode == 0, result.stderr
        assert f"platform: {'linux' if system == 'Linux' else 'darwin'}" in result.stdout
    else:
        assert result.returncode == 2
        assert "unsupported platform" in result.stderr


def test_missing_source_tree_is_detected(tmp_path: Path) -> None:
    lone_scripts = tmp_path / "scripts"
    lone_scripts.mkdir()
    copy = lone_scripts / "install_whisper.sh"
    copy.write_text(SCRIPT.read_text(encoding="utf-8"), encoding="utf-8")
    result = subprocess.run(
        [BASH, str(copy), "--platform", "linux", "--prefix", str(tmp_path / "p"),
         "--python", sys.executable],
        capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "source tree incomplete" in result.stderr


# --------------------------------------------------------------------------- #
# Dry run
# --------------------------------------------------------------------------- #


def test_dry_run_reports_the_plan_and_writes_nothing(tmp_path: Path) -> None:
    prefix = tmp_path / "install"
    result = run_installer("--dry-run", "--platform", "linux", prefix=prefix)
    assert result.returncode == 0, result.stderr
    assert "mode: dry-run" in result.stdout
    assert f"prefix: {prefix.resolve()}" in result.stdout
    assert f"whisper version: {expected_version()}" in result.stdout
    assert "files:" in result.stdout and "plan:" in result.stdout
    assert "OK (dry-run)" in result.stdout
    assert not prefix.exists()

    # Default mode is the dry run.
    default = run_installer("--platform", "linux", prefix=prefix)
    assert default.returncode == 0
    assert "mode: dry-run" in default.stdout


def test_dry_run_json_payload(tmp_path: Path) -> None:
    result = run_installer("--dry-run", "--json", "--platform", "linux",
                           prefix=tmp_path / "install")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["mode"] == "dry-run"
    assert payload["platform"] == "linux"
    assert payload["version"] == expected_version()
    assert payload["files"] > 0 and payload["bytes"] > 0
    assert payload["problems"] == []


# --------------------------------------------------------------------------- #
# Install
# --------------------------------------------------------------------------- #


def test_install_creates_a_working_prefix(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    result = install(prefix)
    assert "installed whisper" in result.stdout
    assert "OK (install)" in result.stdout

    manifest_path = prefix / "install_whisper.json"
    launcher = prefix / "bin" / "whisper"
    package = prefix / "lib" / "whisper_lang"
    assert manifest_path.is_file() and launcher.is_file()
    assert (package / "__init__.py").is_file()
    assert (package / "cli" / "main.py").is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["format"] == "whisp-install-manifest-v1"
    assert manifest["version"] == expected_version()
    assert manifest["platform"] == "linux"
    assert manifest["python"] == sys.executable
    assert manifest["launcher"] == "bin/whisper"
    assert manifest["installed_at"].endswith("+00:00")
    assert manifest["files"]

    # Every declared hash matches the bytes actually on disk.
    for rel, digest in manifest["files"].items():
        target = prefix / rel
        assert target.is_file(), rel
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, rel

    # No byte-code caches leaked into the owned file list.
    assert not any("__pycache__" in rel for rel in manifest["files"])


def test_installed_package_and_launcher_run(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    install(prefix)
    version = expected_version()

    direct = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1]);"
         "import whisper_lang; print(whisper_lang.__version__)",
         str(prefix / "lib")],
        capture_output=True, text=True,
    )
    assert direct.returncode == 0, direct.stderr
    assert direct.stdout.strip() == version

    cli = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv.pop(1));"
         "from whisper_lang.cli.main import main; raise SystemExit(main())",
         str(prefix / "lib"), "--version"],
        capture_output=True, text=True,
    )
    assert cli.returncode == 0, cli.stderr
    assert cli.stdout.strip() == f"whisper {version}"

    launcher = subprocess.run([BASH, str(prefix / "bin" / "whisper"), "--version"],
                              capture_output=True, text=True)
    assert launcher.returncode == 0, launcher.stderr
    assert launcher.stdout.strip() == f"whisper {version}"
    assert "WHISPER_PYTHON" in (prefix / "bin" / "whisper").read_text(encoding="utf-8")


def test_install_json_payload(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    result = run_installer("--install", "--json", "--platform", "linux", prefix=prefix)
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["mode"] == "install"
    assert payload["version"] == expected_version()
    assert payload["files"] > 0
    assert any("version check" in check for check in payload["checks"])
    assert json.loads((prefix / "install_whisper.json").read_text(encoding="utf-8"))["files"]


def test_reinstall_is_idempotent_and_refuses_drift(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    install(prefix)
    manifest = json.loads((prefix / "install_whisper.json").read_text(encoding="utf-8"))
    init_hash = manifest["files"]["lib/whisper_lang/__init__.py"]

    again = install(prefix)
    assert "OK (install)" in again.stdout
    manifest2 = json.loads((prefix / "install_whisper.json").read_text(encoding="utf-8"))
    # The installed tree mirrors the source package exactly, before and after.
    installed = {rel.split("lib/whisper_lang/", 1)[1]
                 for rel in manifest2["files"] if rel.startswith("lib/whisper_lang/")}
    source = {
        path.relative_to(ROOT / "whisper_lang").as_posix()
        for path in (ROOT / "whisper_lang").rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in (".pyc", ".pyo")
    }
    assert installed == source
    assert manifest2["files"]["lib/whisper_lang/__init__.py"] == init_hash
    assert manifest2["version"] == manifest["version"]

    target = prefix / "lib" / "whisper_lang" / "__init__.py"
    original = target.read_text(encoding="utf-8")
    target.write_text(original + "\n# local edit\n", encoding="utf-8")

    refused = run_installer("--install", "--platform", "linux", prefix=prefix)
    assert refused.returncode == 3
    assert "modified owned file" in refused.stderr
    assert "refusing to overwrite" in refused.stderr
    assert "# local edit" in target.read_text(encoding="utf-8")

    forced = run_installer("--install", "--force", "--platform", "linux", prefix=prefix)
    assert forced.returncode == 0, forced.stderr
    assert "# local edit" not in target.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Verify
# --------------------------------------------------------------------------- #


def test_verify_only_accepts_a_clean_install(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    install(prefix)
    result = run_installer("--verify-only", "--platform", "linux", prefix=prefix)
    assert result.returncode == 0, result.stderr
    assert "owned files match their sha256" in result.stdout
    assert "OK (verify)" in result.stdout

    json_result = run_installer("--verify-only", "--json", "--platform", "linux",
                                prefix=prefix)
    assert json_result.returncode == 0
    payload = json.loads(json_result.stdout)
    assert payload["ok"] is True and payload["version"] == expected_version()
    assert payload["problems"] == []


def test_verify_only_reports_tampering(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    install(prefix)
    target = prefix / "lib" / "whisper_lang" / "cli" / "main.py"
    target.write_text("raise SystemExit('tampered')\n", encoding="utf-8")
    result = run_installer("--verify-only", "--platform", "linux", prefix=prefix)
    assert result.returncode == 4
    assert "modified owned file: lib/whisper_lang/cli/main.py" in result.stderr

    json_result = run_installer("--verify-only", "--json", "--platform", "linux",
                                prefix=prefix)
    assert json_result.returncode == 4
    payload = json.loads(json_result.stdout)
    assert payload["ok"] is False
    assert any("modified owned file" in problem for problem in payload["problems"])


def test_verify_without_an_install_fails(tmp_path: Path) -> None:
    result = run_installer("--verify-only", "--platform", "linux",
                           prefix=tmp_path / "nothing-here")
    assert result.returncode == 4
    assert "no installation manifest" in result.stderr


# --------------------------------------------------------------------------- #
# Uninstall
# --------------------------------------------------------------------------- #


def test_uninstall_removes_only_owned_files(tmp_path: Path) -> None:
    prefix = tmp_path / "whisper"
    prefix.mkdir()
    keep = prefix / "keep-me.txt"
    keep.write_text("user data\n", encoding="utf-8")
    install(prefix)
    assert (prefix / "bin" / "whisper").is_file()

    result = run_installer("--uninstall", "--platform", "linux", prefix=prefix)
    assert result.returncode == 0, result.stderr
    assert "OK (uninstall)" in result.stdout
    assert keep.read_text(encoding="utf-8") == "user data\n"
    assert not (prefix / "install_whisper.json").exists()
    assert not (prefix / "bin").exists()
    assert not (prefix / "lib").exists()
    assert [p.name for p in prefix.iterdir()] == ["keep-me.txt"]


def test_uninstall_without_manifest_and_with_drift(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    result = run_installer("--uninstall", "--platform", "linux", prefix=empty)
    assert result.returncode == 4
    assert "nothing to remove" in result.stderr

    prefix = tmp_path / "whisper"
    install(prefix)
    target = prefix / "lib" / "whisper_lang" / "__init__.py"
    target.write_text(target.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    refused = run_installer("--uninstall", "--platform", "linux", prefix=prefix)
    assert refused.returncode == 3
    assert "refusing to remove modified files" in refused.stderr
    assert target.is_file()

    forced = run_installer("--uninstall", "--force", "--platform", "linux", prefix=prefix)
    assert forced.returncode == 0, forced.stderr
    assert not target.exists()
    assert not (prefix / "install_whisper.json").exists()


def main() -> int:
    import inspect
    import tempfile

    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and inspect.isfunction(fn)
    ]
    for name, fn in tests:
        if inspect.signature(fn).parameters:
            with tempfile.TemporaryDirectory() as tmp:
                fn(Path(tmp))
        else:
            fn()
        print(f"ok   {name}")
    print(f"{PASS_TOKEN} all {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
