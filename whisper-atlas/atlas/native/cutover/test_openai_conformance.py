"""OpenAI response conformance checks for ATLAS models, chat, and embeddings."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.openai_http import create_openai_server
from atlas.api.routes_openai import build_model_list, chat_completions
from atlas.native.runtime.native_embeddings import EmbeddingExtractor

PASS_TOKEN = "ATLAS_OPENAI_CONFORMANCE_PASS"


def validate_models(payload: Any) -> None:
    if not isinstance(payload, dict) or payload.get("object") != "list" or not isinstance(payload.get("data"), list):
        raise AssertionError("models response must be an OpenAI list object")
    for model in payload["data"]:
        if not isinstance(model, dict) or not isinstance(model.get("id"), str) or not model["id"]:
            raise AssertionError(f"invalid model record: {model!r}")
        if model.get("object") != "model" or not isinstance(model.get("created"), int):
            raise AssertionError(f"model record has invalid object/created fields: {model!r}")


def validate_chat(payload: Any) -> None:
    if not isinstance(payload, dict) or payload.get("object") != "chat.completion":
        raise AssertionError("chat response object must be chat.completion")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise AssertionError("chat response must contain at least one choice")
    first = choices[0]
    if not isinstance(first, dict) or first.get("index") != 0 or first.get("finish_reason") not in {"stop", "length", "tool_calls"}:
        raise AssertionError(f"invalid choice shape: {first!r}")
    message = first.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise AssertionError("choice message must be an assistant message")
    if not isinstance(message.get("content"), str):
        raise AssertionError("assistant content must be a string")
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        raise AssertionError("chat response is missing usage")
    prompt, completion, total = (usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens"))
    if not all(isinstance(v, int) and v >= 0 for v in (prompt, completion, total)) or prompt + completion != total:
        raise AssertionError(f"invalid usage accounting: {usage!r}")


def validate_embeddings(payload: Any, expected_count: int) -> None:
    if not isinstance(payload, dict) or payload.get("object") != "list":
        raise AssertionError("embeddings response must be a list object")
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != expected_count:
        raise AssertionError("embedding count does not match input count")
    dimensions = set()
    for index, item in enumerate(data):
        vector = item.get("embedding") if isinstance(item, dict) else None
        if item.get("object") != "embedding" or item.get("index") != index or not isinstance(vector, list) or not vector:
            raise AssertionError(f"invalid embedding item {index}")
        if any(not isinstance(x, (int, float)) for x in vector):
            raise AssertionError(f"embedding {index} contains non-numeric values")
        dimensions.add(len(vector))
    if len(dimensions) != 1:
        raise AssertionError("embedding dimensions are inconsistent")
    usage = payload.get("usage")
    if not isinstance(usage, dict) or not isinstance(usage.get("prompt_tokens"), int):
        raise AssertionError("embedding response is missing usage.prompt_tokens")


class _Provider:
    def list_models(self):
        return [{"id": "conformance-fixture", "owned_by": "atlas"}]


def _generate(_prompt: str, _params: dict[str, Any]):
    yield "Conformance"
    yield " response."


def _hidden(token_ids: Sequence[int]) -> list[list[float]]:
    return [[float(token), float(token * token + 1), 1.0] for token in token_ids]


def _request(url: str, payload: dict[str, Any] | None = None) -> tuple[int, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=4) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, body


def run_local_http_conformance() -> dict[str, Any]:
    """Exercise shipped models/chat HTTP routes and embedding response logic."""
    server = create_openai_server("127.0.0.1", 0, model_provider=_Provider(), generate_fn=_generate)
    # This process-local server verifies the shipped OpenAI HTTP transport. The
    # embeddings extractor is the shipped production component; ATLAS currently
    # has no /v1/embeddings HTTP route, so its schema is checked at component level.
    import threading
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, models = _request(base + "/v1/models")
        assert status == 200
        validate_models(models)
        status, chat = _request(base + "/v1/chat/completions", {
            "model": "conformance-fixture", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        assert status == 200
        validate_chat(chat)
        extractor = EmbeddingExtractor(_hidden, "conformance-fixture", 3)
        embeddings = extractor.embed([[1, 2], [3]], normalise=True)
        validate_embeddings(embeddings, 2)
        status, invalid = _request(base + "/v1/chat/completions", {"messages": []})
        assert status == 400 and isinstance(invalid, dict) and "error" in invalid
        return {"models": "passed", "chat": "passed", "embeddings_component": "passed",
                "invalid_request": "passed", "models_seen": len(models["data"]),
                "embedding_dimensions": len(embeddings["data"][0]["embedding"])}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _self_test() -> None:
    _ = validate_models({"object": "list", "data": []})
    _ = validate_chat({"object": "chat.completion", "choices": [{"index": 0,
        "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
    _ = validate_embeddings({"object": "list", "data": [
        {"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
        "usage": {"prompt_tokens": 2}}, 1)
    for validator, data in ((validate_models, {}), (validate_chat, {}),
                            (lambda d: validate_embeddings(d, 1), {"object": "list", "data": []})):
        try:
            validator(data)
        except (AssertionError, TypeError):
            pass
        else:
            raise AssertionError("malformed OpenAI payload accepted")
    result = run_local_http_conformance()
    print(PASS_TOKEN, json.dumps(result, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--live", action="store_true", help="also probe ATLAS_BASE_URL / live native service")
    parser.add_argument("--base-url", default="http://127.0.0.1:18950")
    parser.add_argument("--token", default=PASS_TOKEN)
    args = parser.parse_args(argv)
    result = run_local_http_conformance()
    print(PASS_TOKEN, json.dumps(result, sort_keys=True))
    if args.live:
        models_status, live_models = _request(args.base_url.rstrip("/") + "/v1/models")
        if models_status != 200:
            raise RuntimeError(f"live /v1/models HTTP {models_status}: {live_models}")
        validate_models(live_models)
        embedding_status, embedding_body = _request(args.base_url.rstrip("/") + "/v1/embeddings", {"input": "probe"})
        print("LIVE_MODELS_PASS", json.dumps({"count": len(live_models["data"])}))
        print("LIVE_EMBEDDINGS", embedding_status, json.dumps(embedding_body)[:300])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
