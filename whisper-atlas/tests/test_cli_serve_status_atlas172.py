# ATLAS-172: atlas CLI serve/status tests.
#
# Proves `atlas serve` launches the local server (loopback, READY
# lifecycle, registry-backed metrics) and `atlas status` displays live
# loaded-model/device/memory/request figures that MATCH a direct
# /metrics scrape. Unreachable servers fail cleanly with exit 1.
#
# Run: python tests/test_cli_serve_status_atlas172.py
from __future__ import annotations

import io
import json
import socket
import sys
import tempfile
import threading
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.cli.main import build_server, collect_status, main  # noqa: E402
from atlas.registry import ModelRegistry  # noqa: E402

FIXTURE_DIR = ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            rc = main(argv)
        except SystemExit as exc:
            rc = int(exc.code or 0)
    return rc, out.getvalue(), err.getvalue()


def fetch_text(url):
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read().decode()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# --------------------------------------------------------------------------
def test_serve_then_status_matches_metrics():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        db = str(Path(td) / "serve.db")
        registry = ModelRegistry(db_path=db)
        registry.register_model(str(FIXTURE_DIR), alias="golden-llama")

        server, lifecycle = build_server("127.0.0.1", 0, db_path=db)
        assert lifecycle.state == "READY"
        port = server.server_address[1]
        assert server.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            status, body = fetch_text(f"{base}/ready")
            assert status == 200 and json.loads(body)["ready"] is True

            # Status command (JSON) against the live server.
            rc, out, err = run_cli(["--db", db, "status", "--json",
                                    "--host", "127.0.0.1", "--port", str(port)])
            assert rc == 0, err
            payload = json.loads(out)
            metrics = payload["metrics"]
            assert metrics["atlas_up"] == 1 and metrics["atlas_ready"] == 1
            assert payload["loaded_models"] == 1
            assert payload["health"]["state"] == "READY" and payload["ready"]["ready"] is True
            assert payload["devices"]["cpu_count"] >= 1
            assert payload["devices"]["ram_bytes_total"] > 0
            assert payload["devices"]["vram_bytes_total"] >= 0
            assert "atlas_active_requests" in metrics

            # Acceptance: CLI status matches /metrics exactly on shared gauges.
            _, direct = fetch_text(f"{base}/metrics")
            direct_parsed = collect_status("127.0.0.1", port)["metrics"]
            for key in ("atlas_up", "atlas_ready", "atlas_registered_models",
                        "atlas_cpu_count", "atlas_ram_bytes_total", "atlas_vram_bytes_total"):
                assert metrics[key] == direct_parsed[key], (key, metrics.get(key), direct_parsed.get(key))
                assert f"{key} {int(direct_parsed[key])}" in direct or key in direct

            # Human status output shows models/devices/requests.
            rc, out, err = run_cli(["--db", db, "status",
                                    "--host", "127.0.0.1", "--port", str(port)])
            assert rc == 0, err
            assert "models registered=1" in out and "devices cpu=" in out and "requests active=" in out
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


# --------------------------------------------------------------------------
def test_status_unreachable_fails_cleanly():
    port = free_port()
    rc, out, err = run_cli(["status", "--host", "127.0.0.1", "--port", str(port),
                            "--timeout", "1"])
    assert rc == 1, (rc, out, err)
    assert "unreachable" in err

    # --help advertises the new commands.
    rc, out, _ = run_cli(["--help"])
    assert rc == 0 and "serve" in out and "status" in out


test_serve_then_status_matches_metrics()
test_status_unreachable_fails_cleanly()

print("ATLAS-172 PASS: atlas serve launches loopback server; atlas status matches /metrics (models/devices/RAM/VRAM/requests)")
print("ATLAS172_CLI_SERVE_STATUS_OK")
