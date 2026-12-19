"""WHISP-093: Whisper ATLAS native client stdlib module (`import atlas`)."""

from __future__ import annotations

import json
from typing import Any, Dict, List
from urllib.request import urlopen

from whisper_lang.v2_ai.std_atlas import DEFAULT_BASE_URL, infer as infer
from whisper_lang.v2_ai.std_embed import embed as embed


class AtlasClient:
    """Client for local Whisper ATLAS HTTP API (default `http://127.0.0.1:11435`)."""

    def __init__(self, base_url: str = DEFAULT_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")

    def list_models(self) -> List[Dict[str, Any]]:
        with urlopen(f"{self.base_url}/api/models", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("models", []))

    def chat(self, model: str, prompt: str) -> str:
        return infer(model, prompt, base_url=self.base_url)


def connect(base_url: str = DEFAULT_BASE_URL) -> AtlasClient:
    return AtlasClient(base_url=base_url)
