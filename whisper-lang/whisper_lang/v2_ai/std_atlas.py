"""Whisper's native non-streaming ATLAS inference primitive."""
from __future__ import annotations

import json
import math
import os
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "http://127.0.0.1:11435"
_MAX_REPLY_BYTES = 8 * 1024 * 1024


class AtlasInferenceError(RuntimeError):
    """ATLAS rejected the request, could not be reached, or returned no text."""


def post_atlas_json(
    path: str, payload: dict[str, object], *, base_url: str | None, timeout: float
) -> object:
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("ATLAS timeout must be a positive finite duration")
    endpoint = os.environ.get("WHISPER_ATLAS_URL", DEFAULT_BASE_URL) if base_url is None else base_url
    address = urlsplit(endpoint)
    if (
        address.scheme not in ("http", "https") or not address.hostname
        or address.username is not None or address.query or address.fragment
    ):
        raise ValueError("ATLAS base URL must be an HTTP(S) URL without credentials, query, or fragment")
    request = Request(
        endpoint.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read(_MAX_REPLY_BYTES + 1)
    except HTTPError as exc:
        status = exc.code
        exc.close()
        raise AtlasInferenceError(f"ATLAS returned HTTP {status}") from exc
    except (URLError, OSError, HTTPException) as exc:
        raise AtlasInferenceError(f"ATLAS transport failed: {exc}") from exc
    if len(raw) > _MAX_REPLY_BYTES:
        raise AtlasInferenceError("ATLAS response exceeds the reply limit")
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise AtlasInferenceError("ATLAS response is not valid JSON") from exc


def infer(model: str, prompt: str, *, base_url: str | None = None, timeout: float = 30) -> str:
    """Return one textual completion from ATLAS's OpenAI-compatible endpoint."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("ATLAS model must be a nonempty string")
    if not isinstance(prompt, str):
        raise ValueError("ATLAS prompt must be a string")
    data = post_atlas_json("/v1/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}], "stream": False,
    }, base_url=base_url, timeout=timeout)
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise AtlasInferenceError("ATLAS response does not contain a completion")
    try:
        content = choices[0]["message"]["content"]
    except (KeyError, TypeError) as exc:
        raise AtlasInferenceError("ATLAS response does not contain a completion") from exc
    if not isinstance(content, str):
        raise AtlasInferenceError("ATLAS completion content is not text")
    return content


def main() -> int:
    import pytest

    tests = Path(__file__).with_name("test_whisp2_007_std_atlas.py")
    result = pytest.main([str(tests), "-q", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("WHISP2-007-R2 ATLAS INFER PASSED")
    return int(result)


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    raise SystemExit(main())
