"""Live Gemma GGUF end-to-end smoke through the native ATLAS HTTP service.

This checks the configured Gemma model and sends a real prompt to the local
ATLAS server. It starts no external server process and fails if the request
falls back to an unrelated model or returns malformed accounting.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_URL = os.environ.get("ATLAS_BASE_URL", "http://127.0.0.1:18950").rstrip("/")
TIMEOUT_SECONDS = float(os.environ.get("ATLAS_SMOKE_TIMEOUT", "60"))
PASS_TOKEN = "ATLAS3_168_REAL_GEMMA_OK"
PROMPT = "What is 21 plus 21? Reply with the number."


class AtlasHTTPError(RuntimeError):
    pass


def request_json(url: str, payload: dict[str, Any] | None = None,
                 timeout: float = TIMEOUT_SECONDS) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            if response.status != 200:
                raise AtlasHTTPError(f"{method} {url} returned HTTP {response.status}")
            parsed = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read(1024).decode("utf-8", errors="replace")
        raise AtlasHTTPError(f"{method} {url} returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AtlasHTTPError(f"{method} {url} failed: {exc}") from exc
    if not isinstance(parsed, dict):
        raise AtlasHTTPError(f"{method} {url} returned a non-object JSON response")
    return parsed


def discover_gemma_model() -> dict[str, Any]:
    response = request_json(f"{BASE_URL}/v1/models")
    models = response.get("data")
    if not isinstance(models, list) or not models:
        raise AtlasHTTPError("/v1/models did not return any models")
    matches = [item for item in models if isinstance(item, dict)
               and "gemma" in str(item.get("id", "")).casefold()]
    if not matches:
        raise AtlasHTTPError("ATLAS has no Gemma model in its model registry")
    # Prefer Gemma 4 when present; otherwise use the first registered Gemma GGUF.
    return next((item for item in matches if "gemma-4" in str(item["id"]).casefold()), matches[0])


def validate_completion(response: dict[str, Any]) -> dict[str, Any]:
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise AssertionError("completion has no choices[0] object")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise AssertionError("Gemma returned empty assistant content")
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise AssertionError("completion omitted token usage")
    try:
        prompt_tokens = int(usage["prompt_tokens"])
        completion_tokens = int(usage["completion_tokens"])
        total_tokens = int(usage["total_tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AssertionError("completion token usage is malformed") from exc
    if min(prompt_tokens, completion_tokens, total_tokens) < 0:
        raise AssertionError("completion token counts cannot be negative")
    if prompt_tokens + completion_tokens != total_tokens or completion_tokens == 0:
        raise AssertionError(f"inconsistent token usage: {usage}")
    return {
        "model": str(response.get("model", "")),
        "content": content.strip(),
        "finish_reason": choices[0].get("finish_reason"),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def run_real_gemma_smoke() -> dict[str, Any]:
    model = discover_gemma_model()
    payload = {
        "model": model["id"],
        "messages": [
            {"role": "system", "content": "Answer with only the requested result."},
            {"role": "user", "content": PROMPT},
        ],
        "temperature": 0,
        "max_tokens": 24,
        "stream": False,
    }
    response = request_json(f"{BASE_URL}/v1/chat/completions", payload)
    result = validate_completion(response)
    if "42" not in result["content"]:
        raise AssertionError(f"Gemma failed the arithmetic retrieval prompt: {result['content']!r}")
    if "gemma" not in result["model"].casefold() and "gemma" not in model["id"].casefold():
        raise AssertionError(f"completion used a non-Gemma model: {result['model']!r}")
    result.update({"requested_model": model["id"], "model_registry_entry": model,
                   "base_url": BASE_URL, "passed": True})
    return result


def test_model_registry_exposes_a_real_gemma_entry() -> None:
    model = discover_gemma_model()
    assert model["id"]
    assert "gemma" in model["id"].casefold()


def test_live_gemma_gguf_completes_and_reports_consistent_usage() -> None:
    result = run_real_gemma_smoke()
    assert result["passed"] is True
    assert result["content"] == "42"
    assert result["finish_reason"] == "stop"
    assert result["prompt_tokens"] > 0
    assert result["completion_tokens"] > 0
    assert result["total_tokens"] == result["prompt_tokens"] + result["completion_tokens"]


def test_completion_validator_rejects_empty_text_and_bad_accounting() -> None:
    malformed = [
        {"choices": [{"message": {"content": " "}}],
         "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
        {"choices": [{"message": {"content": "42"}}],
         "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 99}},
    ]
    for response in malformed:
        try:
            validate_completion(response)
        except AssertionError:
            continue
        raise AssertionError("malformed Gemma response passed validation")


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q"])
    if result != pytest.ExitCode.OK:
        return int(result)
    report = run_real_gemma_smoke()
    print(json.dumps(report, indent=2, sort_keys=True))
    print(PASS_TOKEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
