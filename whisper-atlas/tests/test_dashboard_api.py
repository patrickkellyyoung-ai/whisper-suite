"""Dashboard API contract tests verifying valid JSON schemas."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.routes_ollama import ollama_ps, ollama_show
from atlas.api.routes_openai import chat_completions
from atlas.api.telemetry import telemetry_stream


def test_dashboard_telemetry_schema() -> None:
    frames = list(telemetry_stream(max_events=1, interval_s=0.0))
    assert len(frames) == 1
    payload = json.loads(frames[0].split("data: ", 1)[1].strip())
    assert "tick" in payload
    assert "ts" in payload


def test_dashboard_ollama_and_openai_schemas() -> None:
    ps = ollama_ps()
    assert isinstance(ps.get("models"), list)
    show = ollama_show("atlas-tiny:latest")
    assert "details" in show and "modelfile" in show

    chat = chat_completions({"model": "atlas-tiny", "messages": [{"role": "user", "content": "hi"}]})
    assert isinstance(chat, dict)
    assert chat["object"] == "chat.completion"
    assert len(chat["choices"]) == 1


def main() -> int:
    code = pytest.main([__file__, "-q"])
    if code == 0:
        print("DASHBOARD_API_PASS")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
