"""SILICON-130 acceptance: Ollama chat/generate NDJSON compat over HTTP + GPU sampler source."""
import http.server
import json
import sys
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.ollama_compat_v2 import (  # noqa: E402
    OllamaCompatError, SamplerTokenSource, StopFilter, handle_chat,
    handle_generate, make_handler, parse_options,
)
from atlas.silicon.wgpu.kernels.sampler_wgsl import GpuSampler, cpu_sample  # noqa: E402
from atlas.silicon.wgpu_driver import WgpuComputeDriver, get_wgpu_driver  # noqa: E402


def _encode(text: str):
    return list(text.encode("utf-8"))


def _decode_feed(tid: int) -> str:
    return chr(tid) if 0 <= tid < 256 else ""


class StubSource:
    def __init__(self, ids):
        self._ids = list(ids)

    def generate(self, prompt_ids, options):
        yield from self._ids[: options.num_predict]


def test_parse_options_defaults_and_validation():
    o = parse_options(None)
    assert o.num_predict == 128 and o.temperature == 0.0 and o.top_p == 1.0
    o2 = parse_options({"num_predict": -1, "temperature": 0.7, "top_k": 40,
                        "top_p": 0.9, "min_p": 0.05, "seed": 7, "stop": ["END"]})
    assert o2.num_predict == 4096 and o2.top_p == 0.9 and o2.min_p == 0.05
    for bad in ({"temperature": -1}, {"top_p": 0}, {"top_p": 1.5},
                {"min_p": 2}, {"stop": "END"}, {"top_k": "x"}):
        with pytest.raises(OllamaCompatError):
            parse_options(bad)
    with pytest.raises(OllamaCompatError):
        parse_options("not-an-object")


def test_stop_filter_holdback_and_cut():
    f = StopFilter(["END"])
    assert f.push("abE") == "ab"  # partial stop held back
    assert f.push("NDxyz") == ""
    assert f.stopped
    f2 = StopFilter(["END"])
    assert f2.push("hello") == "hello"
    assert f2.flush() == ""


def test_handle_chat_nonstream_aggregates():
    source = StubSource([104, 105, 33])  # h i !
    status, body, is_stream = handle_chat(
        {"model": "m1", "messages": [{"role": "user", "content": "hi"}],
         "stream": False},
        token_source=source, encode=_encode,
        decode_feed=_decode_feed, decode_flush=lambda: "")
    assert status == 200 and is_stream is False
    assert body["message"]["content"] == "hi!"
    assert body["done"] is True and body["eval_count"] >= 3
    assert body["model"] == "m1"


def test_handle_generate_streaming_ndjson_shapes():
    source = StubSource([104, 105, 33])
    status, body, is_stream = handle_generate(
        {"model": "m1", "prompt": "x"},
        token_source=source, encode=_encode,
        decode_feed=_decode_feed, decode_flush=lambda: "")
    assert status == 200 and is_stream is True
    lines = [json.loads(line) for line in body]
    assert lines[0]["response"] == "h" and lines[0]["done"] is False
    assert lines[-1]["done"] is True and lines[-1]["response"] == ""
    assert "eval_count" in lines[-1] and "total_duration" in lines[-1]
    assert "".join(c["response"] for c in lines[:-1]) == "hi!"


def test_handle_validation_errors():
    source = StubSource([])
    with pytest.raises(OllamaCompatError):
        handle_chat({"messages": [{"role": "user", "content": "x"}]},
                    token_source=source, encode=_encode,
                    decode_feed=_decode_feed, decode_flush=lambda: "")
    with pytest.raises(OllamaCompatError):
        handle_generate({"model": "m"}, token_source=source, encode=_encode,
                        decode_feed=_decode_feed, decode_flush=lambda: "")


def test_gpu_sampler_token_source_parity():
    adapters = WgpuComputeDriver.list_adapters()
    if not any("nvidia" in a.device.lower() and a.backend_type == "Vulkan"
               for a in adapters):
        pytest.skip("no NVIDIA Vulkan adapter on this host")
    rng = np.random.default_rng(130)
    vocab = 256
    uniforms = list(rng.random(16))

    def logits_fn(ids):
        step_rng = np.random.default_rng(1000 + len(ids))
        return step_rng.standard_normal(vocab).astype(np.float32)

    drv = get_wgpu_driver(prefer_vendor="NVIDIA", prefer_backend="Vulkan")
    source = SamplerTokenSource(logits_fn, GpuSampler(drv), uniforms=iter(uniforms))
    options = parse_options({"num_predict": 6, "temperature": 0.8, "top_k": 10,
                             "top_p": 0.95})
    got = list(source.generate([1, 2, 3], options))

    expected = []
    ids = [1, 2, 3]
    for step in range(6):
        logits = logits_fn(ids)
        token, _ = cpu_sample(logits[None, :], temperature=0.8, top_k=10,
                              top_p=0.95, uniforms=np.array([uniforms[step]]))
        expected.append(int(token[0]))
        ids.append(int(token[0]))
    assert got == expected


@pytest.fixture()
def compat_server():
    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_handler(lambda: StubSource([104, 105, 33]),
                     encode=_encode, decode_feed=_decode_feed,
                     decode_flush=lambda: "", models=["m1", "m2"]))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _post(url, payload):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_http_chat_stream_and_generate_nonstream(compat_server):
    # Streaming chat: NDJSON lines reconstruct the reply.
    status, body = _post(compat_server + "/api/chat", {
        "model": "m1", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    chunks = [json.loads(line) for line in body.splitlines() if line.strip()]
    assert "".join(c["message"]["content"] for c in chunks[:-1]) == "hi!"
    assert chunks[-1]["done"] is True

    # Non-streaming generate: single JSON object.
    status, body = _post(compat_server + "/api/generate", {
        "model": "m1", "prompt": "x", "stream": False})
    assert status == 200
    parsed = json.loads(body)
    assert parsed["response"] == "hi!" and parsed["done"] is True

    # Tags + version shapes Ollama clients expect.
    with urllib.request.urlopen(compat_server + "/api/tags", timeout=10) as resp:
        tags = json.loads(resp.read().decode("utf-8"))
    assert [m["name"] for m in tags["models"]] == ["m1", "m2"]


def test_http_bad_request_shape(compat_server):
    import urllib.error
    with pytest.raises(urllib.error.HTTPError) as caught:
        _post(compat_server + "/api/chat", {"messages": []})
    assert caught.value.code == 400
    payload = json.loads(caught.value.read().decode("utf-8"))
    assert "error" in payload


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("SILICON-130 PASS: Ollama chat/generate NDJSON compat verified over HTTP")
    raise SystemExit(rc)
