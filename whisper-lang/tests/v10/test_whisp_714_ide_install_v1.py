"""WHISP-714: optional IDE install + full workflow verification.

End-to-end proof of the separate-IDE story: build the WHISP-711 IDE
package and the standalone compiler package, extract both into
fresh dirs, launch the extracted IDE launcher against the extracted
toolchain, and exercise the full workflow over HTTP — health,
source check (valid + invalid), run (real output), build artifact,
and 404 handling — with a scrubbed environment and an empty cwd.
The server is always terminated, even on failure.
"""
import json
import os
import re
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.package_whisper_compiler import package_compiler  # noqa: E402
from scripts.package_whisper_v1_ide import package_ide_v1, verify_ide_v1  # noqa: E402

_SCRUB = {"PYTHONPATH", "WHISPER_TOOLCHAIN_ROOT", "VIRTUAL_ENV", "CONDA_PREFIX"}
SAMPLE = "let x = 20 + 1\nprint(x * 2)\n"


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _SCRUB}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The server's listening-line announcement must reach the pipe now,
    # not sit in a block buffer until shutdown.
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _request(url, payload=None, method=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method or ("POST" if data else "GET"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _read_first_line(proc, timeout=60):
    box = {}

    def reader():
        box["line"] = proc.stdout.readline()

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise AssertionError("IDE server did not print its listening line in time")
    return box.get("line", "")


@pytest.fixture(scope="module")
def ide_server(tmp_path_factory):
    work = tmp_path_factory.mktemp("ide-workflow")
    compiler_zip = work / "compiler.zip"
    package_compiler(compiler_zip)
    ide_zip = work / "whisper-ide-v1.0.0.zip"
    package_ide_v1(ide_zip)
    verify_ide_v1(ide_zip)

    toolchain = work / "toolchain"
    ide_pkg = work / "idepkg"
    with zipfile.ZipFile(compiler_zip) as archive:
        archive.extractall(toolchain)
    with zipfile.ZipFile(ide_zip) as archive:
        archive.extractall(ide_pkg)

    # Separation invariants on the extracted trees.
    assert (toolchain / "whisper_lang" / "cli" / "main.py").is_file()
    assert not (ide_pkg / "whisper_lang").exists()
    assert (ide_pkg / "run_whisper_ide.py").is_file()
    assert (ide_pkg / "ide" / "index.html").is_file()

    empty_cwd = work / "cwd"
    empty_cwd.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(ide_pkg / "run_whisper_ide.py"),
         "--toolchain-root", str(toolchain), "--port", "0"],
        cwd=str(empty_cwd), env=_clean_env(),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        stdin=subprocess.DEVNULL)
    try:
        first = _read_first_line(proc)
        match = re.search(r"http://127\.0\.0\.1:(\d+)", first or "")
        assert match, f"no listening line from IDE server; got {first!r}"
        yield f"http://127.0.0.1:{match.group(1)}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=15)


def test_health_and_capabilities(ide_server):
    status, body = _request(ide_server + "/health")
    assert status == 200 and body["ok"] is True
    assert body.get("version")
    status, caps = _request(ide_server + "/api/lsp/capabilities")
    assert status == 200 and "capabilities" in caps


def test_check_valid_and_invalid(ide_server):
    status, body = _request(ide_server + "/api/check", {"source": SAMPLE})
    assert status == 200 and body["ok"] is True and body["errors"] == []
    status, bad = _request(ide_server + "/api/check",
                           {"source": "let = = broken\n"})
    assert status == 200 and bad["ok"] is False and bad["errors"]


def test_run_and_build_workflow(ide_server):
    status, ran = _request(ide_server + "/api/run", {"source": SAMPLE})
    assert status == 200 and ran["ok"] is True
    assert ran["output"] == ["42"]

    status, built = _request(ide_server + "/api/build", {"source": SAMPLE})
    assert status == 200 and built["ok"] is True
    assert "print(" in built["artifact"]

    status, failed = _request(
        ide_server + "/api/run", {"source": "print(undefined_xyz_714)\n"})
    assert status == 200 and failed["ok"] is False and failed["error"]


def test_error_shapes(ide_server):
    with pytest.raises(urllib.error.HTTPError) as caught:
        _request(ide_server + "/no-such-route")
    assert caught.value.code == 404
    payload = json.loads(caught.value.read().decode("utf-8"))
    assert payload["error"]["code"] == "NOT_FOUND"

    with pytest.raises(urllib.error.HTTPError) as caught400:
        _request(ide_server + "/api/run", {"not_source": 1})
    assert caught400.value.code == 400
    payload400 = json.loads(caught400.value.read().decode("utf-8"))
    assert payload400["error"]["code"] == "BAD_REQUEST"


def test_launcher_refuses_missing_toolchain(tmp_path):
    # The extracted launcher must refuse to run without a toolchain
    # root (it never falls back to an embedded/private compiler).
    ide_zip = tmp_path / "ide.zip"
    package_ide_v1(ide_zip)
    ide_pkg = tmp_path / "idepkg"
    with zipfile.ZipFile(ide_zip) as archive:
        archive.extractall(ide_pkg)
    proc = subprocess.run(
        [sys.executable, str(ide_pkg / "run_whisper_ide.py"), "--port", "0"],
        cwd=str(tmp_path), env=_clean_env(), capture_output=True, text=True,
        timeout=60, stdin=subprocess.DEVNULL)
    assert proc.returncode != 0
    assert "toolchain" in (proc.stderr + proc.stdout).lower()


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: extracted IDE + toolchain run the full check/run/build workflow over HTTP")
        print("WHISP-714 PASS: optional IDE install + full workflow verification test")
    raise SystemExit(rc)
