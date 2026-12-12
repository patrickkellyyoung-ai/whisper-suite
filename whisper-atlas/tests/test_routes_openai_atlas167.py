# ATLAS-167: OpenAI-compatible GET /v1/models tests.
#
# Proves the exact OpenAI JSON contract ({"object":"list","data":[{id,
# object:"model",created:int,owned_by}]}), provider normalization over
# dicts/objects/callables AND the real atlas.registry.ModelRegistry,
# ISO-8601 registered_at -> epoch conversion, duplicate-id rejection,
# retrieval + OpenAI-shaped 404, 405, and non-route passthrough.
#
# Run: python tests/test_routes_openai_atlas167.py
from __future__ import annotations

import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.api.routes_openai import (  # noqa: E402
    build_model_list,
    build_model_object,
    handle_models_route,
)
from atlas.registry import ModelRegistry  # noqa: E402

FIXTURE_DIR = ROOT / "fixtures" / "golden_llama_tiny" / "single_safetensors"
FIXTURE_FILE = FIXTURE_DIR / "model.safetensors"
NOW = 1765500000


def check_schema(payload):
    assert set(payload.keys()) == {"object", "data"}, payload.keys()
    assert payload["object"] == "list"
    assert isinstance(payload["data"], list)
    for entry in payload["data"]:
        assert set(entry.keys()) == {"id", "object", "created", "owned_by"}, entry
        assert isinstance(entry["id"], str) and entry["id"]
        assert entry["object"] == "model"
        assert isinstance(entry["created"], int) and not isinstance(entry["created"], bool)
        assert isinstance(entry["owned_by"], str) and entry["owned_by"]


# --------------------------------------------------------------------------
def test_schema_and_normalization_forms():
    models = [
        {"id": "zeta", "created": 123, "owned_by": "someone"},
        SimpleNamespace(alias="alpha", registered_at="2026-12-11T22:00:00+00:00"),
        {"model_id": "mdl_abc"},  # no created -> injected now
    ]
    payload = build_model_list(models, now=NOW)
    check_schema(payload)
    ids = [e["id"] for e in payload["data"]]
    assert ids == ["alpha", "mdl_abc", "zeta"], ids  # sorted deterministically
    by_id = {e["id"]: e for e in payload["data"]}
    expected_epoch = int(datetime(2026, 12, 11, 22, 0, 0, tzinfo=timezone.utc).timestamp())
    assert by_id["alpha"]["created"] == expected_epoch
    assert by_id["mdl_abc"]["created"] == NOW
    assert by_id["zeta"]["created"] == 123 and by_id["zeta"]["owned_by"] == "someone"
    assert by_id["alpha"]["owned_by"] == "atlas"

    # Callable and list_models-object providers normalize identically.
    assert build_model_list(lambda: models, now=NOW) == payload
    class Reg:
        def list_models(self): return models
    assert build_model_list(Reg(), now=NOW) == payload

    # Single object + empty provider.
    assert build_model_object(models[1], now=NOW)["id"] == "alpha"
    assert build_model_list([], now=NOW) == {"object": "list", "data": []}
    assert build_model_list(None, now=NOW) == {"object": "list", "data": []}


# --------------------------------------------------------------------------
def test_real_registry_models_surface_by_alias():
    with tempfile.TemporaryDirectory() as td:
        registry = ModelRegistry(db_path=str(Path(td) / "reg.db"))
        registry.register_model(str(FIXTURE_DIR), alias="golden-llama")
        registry.register_model(str(FIXTURE_FILE), alias="tiny-file")

        status, payload = handle_models_route("GET", "/v1/models", registry)
        assert status == 200, payload
        check_schema(payload)
        ids = [e["id"] for e in payload["data"]]
        assert ids == ["golden-llama", "tiny-file"], ids
        # created came from the registry's registered_at (real, recent epoch).
        assert all(e["created"] > 1700000000 for e in payload["data"]), payload

        status, payload = handle_models_route("GET", "/v1/models/golden-llama", registry)
        assert status == 200 and payload["id"] == "golden-llama" and payload["object"] == "model"

        status, payload = handle_models_route("GET", "/v1/models/nope", registry)
        assert status == 404, payload
        assert set(payload.keys()) == {"error"}
        assert set(payload["error"].keys()) == {"message", "type", "code"}
        assert payload["error"]["code"] == "model_not_found"
        assert "nope" in payload["error"]["message"]


# --------------------------------------------------------------------------
def test_duplicates_and_routing_edges():
    dupes = [{"id": "x"}, {"alias": "x"}]
    try:
        build_model_list(dupes, now=NOW)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate ids silently merged")

    # Method handling + unrelated paths.
    status, payload = handle_models_route("POST", "/v1/models", [])
    assert status == 405 and payload["error"]["code"] == "method_not_allowed"
    assert handle_models_route("GET", "/health", []) is None
    assert handle_models_route("GET", "/v1/chat/completions", []) is None
    assert handle_models_route("GET", "/v1/models", [], now=NOW) == (200, {"object": "list", "data": []})
    status, payload = handle_models_route("GET", "/v1/models/", [], now=NOW)
    assert status == 200
    status, payload = handle_models_route("GET", "/v1/models/a%20b", [{"id": "a b"}], now=NOW)
    assert status == 200 and payload["id"] == "a b"  # URL-decoded lookup

    # A provider that explodes yields the OpenAI 500 envelope, not a crash.
    def boom():
        raise RuntimeError("registry on fire")
    status, payload = handle_models_route("GET", "/v1/models", boom)
    assert status == 500 and payload["error"]["code"] == "internal_error"
    assert "registry on fire" in payload["error"]["message"]


test_schema_and_normalization_forms()
test_real_registry_models_surface_by_alias()
test_duplicates_and_routing_edges()

print("ATLAS-167 PASS: /v1/models matches OpenAI contract from real registry (alias ids), retrieval + OpenAI errors correct")
print("ATLAS167_OPENAI_MODELS_OK")
