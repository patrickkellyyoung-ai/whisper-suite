import hashlib
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import package_compiler, verify_package
from whisper_lang import __version__


def test_real_package_contains_compiler_runtime_stdlib_and_no_ide(tmp_path):
    output = tmp_path / "compiler.zip"
    report = package_compiler(output)
    manifest = verify_package(output)
    files = manifest["files"]
    assert "whisper_lang/cli/main.py" in files
    assert "whisper_lang/frontend/parser.py" in files
    assert "whisper_lang/runtime/memory.py" in files
    assert "scripts/install_whisper_cli.py" in files
    assert any(name.startswith("whisper_lang/stdlib/") for name in files)
    assert not any(name.startswith(("ide/", "tests/", "target/")) for name in files)
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    with zipfile.ZipFile(output) as archive:
        original = ROOT / "whisper_lang" / "runtime" / "resources.py"
        assert archive.read("whisper_lang/runtime/resources.py") == original.read_bytes()


def test_extracted_package_installs_real_launcher_and_runs_guest_outside_repo(tmp_path):
    archive = tmp_path / "compiler.zip"
    package_compiler(archive)
    source = tmp_path / "permanent extracted source"
    with zipfile.ZipFile(archive) as package:
        package.extractall(source)
    bin_dir = tmp_path / "installed bin"
    result = subprocess.run(
        [sys.executable, str(source / "scripts" / "install_whisper_cli.py"),
         "--install", "--bin-dir", str(bin_dir), "--no-path"],
        cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    shell = subprocess.list2cmdline([os.environ.get("COMSPEC", "cmd.exe")])
    version = subprocess.run(f'{shell} /d /s /c "whisper --version"',
                             cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
    assert version.returncode == 0, version.stderr
    assert version.stdout.strip() == f"whisper {__version__}"
    program = tmp_path / "program.wh"
    program.write_text("let result = 6 * 7\nprint(result)\n", encoding="utf-8")
    run = subprocess.run(f'{shell} /d /s /c "whisper run program.wh"',
                         cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == ["42"]
    bootstrap = (bin_dir / "whisper-launcher.py").read_text(encoding="utf-8")
    assert repr(str(source.resolve())) in bootstrap
    assert not (source / "ide").exists()


def test_reproducible_archive_from_same_immutable_source_snapshot(tmp_path):
    initial = tmp_path / "snapshot.zip"
    package_compiler(initial)
    source = tmp_path / "snapshot"
    with zipfile.ZipFile(initial) as archive:
        archive.extractall(source)
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    package_compiler(a, source_root=source)
    package_compiler(b, source_root=source)
    assert a.read_bytes() == b.read_bytes()


def test_actual_source_tampering_is_detected(tmp_path):
    original, altered = tmp_path / "original.zip", tmp_path / "altered.zip"
    package_compiler(original)
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(altered, "w") as target:
        for info in source.infolist():
            data = source.read(info.filename)
            if info.filename == "whisper_lang/cli/main.py":
                data += b"\n# altered source\n"
            target.writestr(info, data)
    with pytest.raises(ValueError, match="checksum"):
        verify_package(altered)


def test_missing_source_does_not_replace_existing_artifact(tmp_path):
    output = tmp_path / "existing.zip"
    output.write_bytes(b"existing user artifact")
    with pytest.raises(FileNotFoundError):
        package_compiler(output, source_root=tmp_path)
    assert output.read_bytes() == b"existing user artifact"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_170_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
