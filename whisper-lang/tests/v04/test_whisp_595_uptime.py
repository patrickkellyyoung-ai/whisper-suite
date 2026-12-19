"""Run the actual .wh demo against real successful and failed loopback requests."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from whisper_lang.runtime.pyimport import execute_wh_with_pyimport
from whisper_lang.stdlib.mock_http import MockHTTP, Response

DEMO = ROOT / "examples" / "uptime_monitor.wh"


@pytest.mark.parametrize("status,healthy", [(200, True), (503, False), (404, False)])
def test_actual_demo_reports_http_status(status, healthy, monkeypatch, capsys):
    with MockHTTP().route("GET", "/health", Response(b"real endpoint response", status)) as server:
        monkeypatch.setenv("WHISPER_MONITOR_URL", server.url + "/health")
        assert execute_wh_with_pyimport(DEMO.read_text()) is healthy
        report = json.loads(capsys.readouterr().out)
        assert report["status"] == status and report["elapsed_ms"] >= 0
        assert report["state"] == ("OK" if healthy else "ALERT")
        assert report["detail"] == "real endpoint response"
        assert len(server.requests) == 1


def test_connection_failure_is_explicit_alert(monkeypatch, capsys):
    with MockHTTP() as server:
        address = server.url
    monkeypatch.setenv("WHISPER_MONITOR_URL", address)
    assert execute_wh_with_pyimport(DEMO.read_text()) is False
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "ALERT" and report["status"] is None
    assert report["detail"]


def test_real_standalone_cli_and_missing_configuration():
    with MockHTTP().route("GET", "/health", Response(b"online")) as server:
        env = dict(os.environ, WHISPER_MONITOR_URL=server.url + "/health")
        run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "run", str(DEMO)],
                             cwd=ROOT, env=env, capture_output=True, text=True, timeout=10, check=True)
        report = json.loads(run.stdout.splitlines()[0])
        assert report["state"] == "OK" and report["status"] == 200
    env = dict(os.environ)
    env.pop("WHISPER_MONITOR_URL", None)
    run = subprocess.run([sys.executable, "-m", "whisper_lang.cli.main", "run", str(DEMO)],
                         cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
    assert run.returncode != 0 and "WHISPER_MONITOR_URL" in run.stderr


def main():
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("WHISP-595 PASS")
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
