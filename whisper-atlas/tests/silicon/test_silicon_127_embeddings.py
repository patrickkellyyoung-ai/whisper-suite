"""SILICON-127 acceptance: OpenAI /v1/embeddings over the pure-silicon engine.

Run: python tests/silicon/test_silicon_127_embeddings.py
"""
from __future__ import annotations

import base64
import json
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from atlas.silicon.api_embeddings import (  # noqa: E402
    EmbeddingModel, handle_embeddings_request, make_server, tokenize,
)


def _model():
    return EmbeddingModel(dim=64)


def test_single_text_embedding_shape_and_unit_norm():
    m = _model()
    status, doc = handle_embeddings_request(
        {"input": "hello pure silicon world", "model": "pure-silicon-embed-256"}, m)
    assert status == 200, doc
    assert doc["object"] == "list" and doc["model"] == "pure-silicon-embed-256"
    assert len(doc["data"]) == 1 and doc["data"][0]["object"] == "embedding"
    vec = doc["data"][0]["embedding"]
    assert len(vec) == 64
    norm = sum(v * v for v in vec) ** 0.5
    assert abs(norm - 1.0) < 1e-5, norm
    assert doc["usage"]["prompt_tokens"] == len(tokenize("hello pure silicon world"))


def test_batch_inputs_and_determinism():
    m = _model()
    payload = {"input": ["the cat sat", "the dog sat", "quantum chromodynamics"]}
    s1, d1 = handle_embeddings_request(payload, m)
    s2, d2 = handle_embeddings_request(payload, m)
    assert s1 == s2 == 200 and d1 == d2
    assert [x["index"] for x in d1["data"]] == [0, 1, 2]


def test_semantic_closeness_ordering():
    m = _model()
    rows = m.embed_texts(["the cat sits on the mat",
                          "the cat sits on the rug",
                          "zebra xylophone quantum flux"]).cpu()

    def cos(a, b):
        return float((a @ b) / (a.norm() * b.norm()))

    assert cos(rows[0], rows[1]) > cos(rows[0], rows[2]) + 0.2


def test_dimensions_truncation_renormalized():
    m = _model()
    status, doc = handle_embeddings_request(
        {"input": "truncate me please", "dimensions": 16}, m)
    assert status == 200
    vec = doc["data"][0]["embedding"]
    assert len(vec) == 16
    assert abs(sum(v * v for v in vec) ** 0.5 - 1.0) < 1e-5


def test_base64_encoding_format_roundtrip():
    m = _model()
    status, doc = handle_embeddings_request(
        {"input": "encode me", "encoding_format": "base64", "dimensions": 8}, m)
    assert status == 200
    raw = base64.b64decode(doc["data"][0]["embedding"])
    vals = struct.unpack("<8f", raw)
    assert abs(sum(v * v for v in vals) ** 0.5 - 1.0) < 1e-4


def test_token_id_inputs():
    m = _model()
    status, doc = handle_embeddings_request({"input": [[1, 2, 3], [4, 5]]}, m)
    assert status == 200 and len(doc["data"]) == 2
    assert doc["usage"]["prompt_tokens"] == 5


def test_error_shapes():
    m = _model()
    cases = [
        ({}, "input"),
        ({"input": 12345}, "input must be"),
        ({"input": ""}, "empty"),
        ({"input": "hi", "dimensions": 999}, "dimensions"),
        ({"input": "hi", "encoding_format": "hex"}, "encoding_format"),
        ({"input": [[ ]]}, "non-empty lists"),
        ("not-a-dict", "JSON object"),
    ]
    for payload, needle in cases:
        status, doc = handle_embeddings_request(payload, m)
        assert status == 400, (payload, doc)
        err = doc["error"]
        assert err["type"] == "invalid_request_error" and needle in err["message"], err


def test_live_http_server():
    m = _model()
    server = make_server(port=0, model_obj=m)
    try:
        port = server.server_address[1]
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(base + "/healthz", timeout=30) as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok" and health["dim"] == 64

        body = json.dumps({"input": ["live server test", "second text"],
                           "model": "pure-silicon-embed-256"}).encode()
        req = urllib.request.Request(base + "/v1/embeddings", data=body,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        with urllib.request.urlopen(req, timeout=30) as r:
            assert r.status == 200
            doc = json.loads(r.read().decode())
        assert len(doc["data"]) == 2 and len(doc["data"][0]["embedding"]) == 64

        bad = json.dumps({"nope": 1}).encode()
        req = urllib.request.Request(base + "/v1/embeddings", data=bad,
                                     headers={"Content-Type": "application/json"},
                                     method="POST")
        try:
            urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as e:
            assert e.code == 400
            errdoc = json.loads(e.read().decode())
            assert "error" in errdoc
        else:
            raise AssertionError("expected HTTP 400 for missing input")
        print(f"  live server on 127.0.0.1:{port} device={m.device}")
    finally:
        server.shutdown()
        server.server_close()


def test_gpu_bridge_live():
    from atlas.silicon.nvrtc_driver import get_driver
    assert torch.cuda.is_available()
    drv = get_driver()
    assert "nvrtc" in str(drv._nvrtc_path).lower()
    m = _model()
    assert m.device.startswith("cuda"), m.device
    print(f"bridge: {drv._nvrtc_path.name} on {torch.cuda.device_count()} GPU(s); embeddings on {m.device}")


def main() -> int:
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"  ok {t.__name__}")
    print(f"WHISP-SILICON-127 PASS: /v1/embeddings endpoint ({len(tests)} tests)")
    print("SILICON127_EMBEDDINGS_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
