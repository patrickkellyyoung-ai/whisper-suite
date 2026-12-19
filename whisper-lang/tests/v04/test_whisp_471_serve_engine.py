"""WHISP-471: Tests for reactive 1-file web app engine (`whisper serve app.wh`)."""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.web.serve_engine import WhisperWebApp


def test_reactive_one_file_web_app() -> None:
    src = (
        "state count = 0\n"
        'state greeting = "hello whisper"\n'
    )
    app = WhisperWebApp.from_wh_source(src, title="CounterApp")
    base_url = app.start_background()
    try:
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "CounterApp" in html
            assert "count</b>: 0" in html

        req = urllib.request.Request(
            f"{base_url}/api/state",
            data=json.dumps({"count": 5}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            updated = json.loads(resp.read().decode("utf-8"))
            assert updated["count"] == 5

        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html2 = resp.read().decode("utf-8")
            assert "count</b>: 5" in html2
    finally:
        app.stop()


def main() -> int:
    test_reactive_one_file_web_app()
    print("WHISP-471 PASS: reactive 1-file web app engine verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
