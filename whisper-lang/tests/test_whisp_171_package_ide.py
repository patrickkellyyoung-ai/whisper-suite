import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import package_compiler, verify_package
from scripts.package_whisper_ide import package_ide


def test_real_optional_ide_archive_never_embeds_compiler(tmp_path):
    archive = tmp_path / "ide.zip"
    package_ide(archive)
    manifest = verify_package(archive)
    members = manifest["files"]
    assert "ide/index.html" in members and "ide/server.py" in members
    assert "ide/debug_bridge.py" in members and "run_whisper_ide.py" in members
    assert any(name.startswith("ide/js/") for name in members)
    assert not any(name.startswith(("whisper_lang/", "whisper_core/", "target/", "tests/")) for name in members)
    assert manifest["external_toolchain_required"] and not manifest["compiler_embedded"]
    with zipfile.ZipFile(archive) as package:
        assert package.read("ide/server.py") == (ROOT / "ide" / "server.py").read_bytes()


def test_extracted_backend_runs_real_external_compiler_and_apex_remains_optional(tmp_path):
    compiler_zip, ide_zip = tmp_path / "compiler.zip", tmp_path / "ide.zip"
    package_compiler(compiler_zip)
    package_ide(ide_zip)
    compiler, optional_ide = tmp_path / "compiler", tmp_path / "optional ide"
    for archive, destination in ((compiler_zip, compiler), (ide_zip, optional_ide)):
        with zipfile.ZipFile(archive) as package:
            package.extractall(destination)
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    process = subprocess.Popen(
        [sys.executable, "-I", "-u", str(optional_ide / "run_whisper_ide.py"),
         "--toolchain-root", str(compiler), "--port", "0"],
        cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    deadline = threading.Timer(10, process.kill)
    deadline.daemon = True
    deadline.start()
    try:
        line = process.stdout.readline()
        deadline.cancel()
        if not line:
            raise AssertionError(f"backend exited before readiness: {process.stderr.read()}")
        assert "listening on http://127.0.0.1:" in line, line
        url = line.split("listening on ", 1)[1].strip()
        with urllib.request.urlopen(url + "/health", timeout=5) as response:
            health = json.load(response)
        assert health["ok"] and health["loopback"]
        request = urllib.request.Request(
            url + "/api/apex/chat", data=json.dumps({"messages": [{"role": "user", "content": "test"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(request, timeout=5)
        with error.value as response:
            assert response.code == 503
            assert json.load(response)["error"]["code"] == "APEX_NOT_CONFIGURED"
        request = urllib.request.Request(
            url + "/api/run", data=json.dumps({"source": "let total = 6 * 7\nprint(total)\n"}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            result = json.load(response)
        assert result["ok"] and result["output"] == ["42"]
        assert not (optional_ide / "whisper_lang").exists()
    finally:
        deadline.cancel()
        if process.poll() is None:
            process.terminate()
        try:
            process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate(timeout=5)
        deadline.join(5)


def test_extracted_launcher_requires_explicit_external_toolchain(tmp_path):
    archive, destination = tmp_path / "ide.zip", tmp_path / "ide"
    package_ide(archive)
    with zipfile.ZipFile(archive) as package:
        package.extractall(destination)
    env = dict(os.environ)
    env.pop("WHISPER_TOOLCHAIN_ROOT", None)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [sys.executable, "-I", str(destination / "run_whisper_ide.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0 and "toolchain-root" in result.stderr


def test_missing_ide_assets_do_not_replace_existing_package(tmp_path):
    archive = tmp_path / "existing.zip"
    archive.write_bytes(b"existing artifact")
    with pytest.raises(FileNotFoundError, match="IDE"):
        package_ide(archive, source_root=tmp_path)
    assert archive.read_bytes() == b"existing artifact"


def main() -> int:
    result = pytest.main([__file__, "-q"])
    if result == 0:
        print("WHISP_171_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
