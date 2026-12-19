"""End-to-end verification of Whisper APEX v2.0 Full UI & Server Cutover."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex.server.app import ApexStudioHandler, ApexStudioState


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_json(url: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_apex_v2_server_endpoints_and_ui_cutover(tmp_path: Path):
    state = ApexStudioState(db_path=tmp_path / "test_apex.db")
    server = ThreadingHTTPServer(("127.0.0.1", 0), ApexStudioHandler)
    server.state = state  # type: ignore[attr-defined]
    server.ui_root = ROOT / "ui"  # type: ignore[attr-defined]
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        health = _get_json(f"{base}/health")
        assert health["status"] == "ok"
        assert health["version"] == "2.0.0"

        overview = _get_json(f"{base}/api/v2/overview")
        assert overview["version"] == "2.0.0"
        assert overview["studio"]["total_v2_modules"] >= 100
        assert overview["atlas_v3"]["available"] is True
        assert overview["atlas_v3"]["plugin"]["quantized_gguf_supported"] is True

        # Create unlimited-persona cast room (6+ personas)
        code, created = _post_json(
            f"{base}/api/v2/cast",
            {
                "name": "Ten-Bot Squad",
                "mode": "roundtable",
                "personas": [f"Bot{i}" for i in range(10)],
            },
        )
        assert code == 201
        assert len(created["room"]["personas"]) == 10

        mcp = _get_json(f"{base}/api/v2/mcp/discover")
        assert any(s["port"] == 8000 for s in mcp["servers"])

        with urllib.request.urlopen(f"{base}/index.html", timeout=5) as resp:
            html = resp.read().decode("utf-8")
        for pane_id in ("pane-v2cast", "pane-v2mcp", "pane-v2atlas", "pane-v2mm"):
            assert pane_id in html
    finally:
        server.shutdown()
        server.server_close()
