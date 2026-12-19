"""Real bundled interpreter/launcher execution with host Python disabled."""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.package_whisper_v1_compiler import PackageError, package_compiler, verify_package
from scripts import package_whisper_v1_compiler as packager


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    directory = tmp_path_factory.mktemp("compiler_bundle")
    archive = directory / "compiler.zip"
    report = package_compiler(archive)
    extracted = directory / "isolated bundle \u03bb"
    extracted.mkdir()
    with zipfile.ZipFile(archive) as package:
        package.extractall(extracted)
    return archive, extracted, report


def _environment():
    return dict(os.environ, PATH="", PYTHONHOME=r"C:\unavailable\python",
                PYTHONPATH=r"C:\unavailable\modules")


def test_actual_bundled_runtime_is_isolated_and_native_stdlib_loads(bundle):
    archive, extracted, report = bundle
    runtime = extracted / "runtime" / "python.exe"
    code = (
        'import sys,json,sqlite3,ssl,ctypes,asyncio;'
        'print(json.dumps({"isolated":sys.flags.isolated,"ignore_env":sys.flags.ignore_environment,'
        '"executable":sys.executable,"paths":sys.path,"sqlite":sqlite3.sqlite_version,"ssl":ssl.OPENSSL_VERSION}))'
    )
    result = subprocess.run([str(runtime), "-c", code], cwd=extracted, env=_environment(),
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["isolated"] == data["ignore_env"] == 1
    assert Path(data["executable"]) == runtime
    assert all(not Path(path).is_relative_to(Path(sys.base_prefix)) for path in data["paths"])
    assert data["sqlite"] and "OpenSSL" in data["ssl"]
    manifest = verify_package(archive)
    assert "runtime/LICENSE.txt" in manifest["files"] and "whisper.exe" in manifest["files"]
    assert report["bytes"] == archive.stat().st_size
    print(f"BUNDLED_RUNTIME_OK isolated={data['isolated']} sqlite={data['sqlite']} payload_files={report['payload_files']}")


def test_real_console_launcher_version_whisper_run_and_js_build(bundle, tmp_path):
    _, extracted, _ = bundle
    executable = extracted / "whisper.exe"
    version = subprocess.run([str(executable), "--version"], cwd=tmp_path, env=_environment(),
                             capture_output=True, text=True, timeout=15)
    assert version.returncode == 0 and version.stdout.strip() == "whisper 1.0.0"
    source = tmp_path / 'actual app \u03bb.wh'
    source.write_text("fn main():\n    let answer = 6 * 7\n    print(answer)\n    return 0\n", encoding="utf-8")
    run = subprocess.run([str(executable), "run", str(source)], cwd=tmp_path, env=_environment(),
                         capture_output=True, text=True, timeout=15)
    assert run.returncode == 0 and run.stdout.strip() == "42", run.stderr
    output = tmp_path / "actual app.js"
    built = subprocess.run([str(executable), "build", str(source), "--js", "-o", str(output)],
                           cwd=tmp_path, env=_environment(), capture_output=True, text=True, timeout=15)
    assert built.returncode == 0, built.stderr
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run([node, str(output)], cwd=tmp_path, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0 and result.stdout.strip() == run.stdout.strip(), result.stderr
    print(f"BUNDLED_COMPILER_OK version={version.stdout.strip()} whisper_run={run.stdout.strip()} compiled_js={result.stdout.strip()}")


def test_launcher_preserves_program_exit_failures(bundle, tmp_path):
    _, extracted, _ = bundle
    source = tmp_path / "broken.wh"
    source.write_text("fn main():\n    return 1 / 0\n", encoding="utf-8")
    result = subprocess.run([str(extracted / "whisper.exe"), "run", str(source)],
                            cwd=tmp_path, env=_environment(), capture_output=True, text=True, timeout=15)
    assert result.returncode != 0 and "division by zero" in result.stderr


def test_payload_tampering_is_detected_before_install_or_execution(bundle, tmp_path):
    archive, _, _ = bundle
    corrupted = tmp_path / "corrupted.zip"
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(corrupted, "w") as changed:
        for info in original.infolist():
            data = original.read(info.filename)
            if info.filename == "whisper-launcher.py":
                data += b"\nraise RuntimeError('tampered')\n"
            changed.writestr(info, data)
    with pytest.raises(ValueError, match="checksum/size mismatch"):
        verify_package(corrupted)


def test_missing_runtime_never_replaces_existing_output(tmp_path):
    output = tmp_path / "preserved.zip"
    output.write_bytes(b"existing nonempty output")
    missing = tmp_path / "missing-runtime"
    missing.mkdir()
    with pytest.raises(PackageError, match="required CPython runtime"):
        package_compiler(output, python_home=missing)
    assert output.read_bytes() == b"existing nonempty output"
    assert list(tmp_path.glob("*.part")) == []


def test_failed_final_runtime_validation_never_publishes_bundle(bundle, tmp_path, monkeypatch):
    archive, extracted, _ = bundle
    with zipfile.ZipFile(archive) as original:
        runtime = {name: original.read(name) for name in original.namelist() if name.startswith("runtime/")}
    monkeypatch.setattr(packager, "_runtime_snapshot", lambda home: runtime)
    monkeypatch.setattr(packager, "_compile_launcher", lambda: (extracted / "whisper.exe").read_bytes())

    def fail_final_check(staging):
        verify_package(staging)
        raise PackageError("injected final runtime validation failure")

    monkeypatch.setattr(packager, "_smoke_bundle", fail_final_check)
    output = tmp_path / "preserved.zip"
    output.write_bytes(b"previous verified output")
    with pytest.raises(PackageError, match="final runtime validation failure"):
        package_compiler(output)
    assert output.read_bytes() == b"previous verified output"
    assert list(tmp_path.glob("*.part")) == []


def main() -> int:
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP_710_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
