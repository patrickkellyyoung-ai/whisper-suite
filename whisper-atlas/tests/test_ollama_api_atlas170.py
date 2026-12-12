"""ATLAS-170: Ollama-style client lists models and generates real text over HTTP.

A real ``AtlasHTTPServer`` (ephemeral port, own thread) serves the golden
Llama fixture; an Ollama-style client (stdlib ``urllib`` / raw sockets) lists
models, generates, chats, streams NDJSON, and hits every error path. The model
output is checked against an INDEPENDENT reference: the golden greedy
continuation ``expected_greedy_next_8`` produced by the fixture generator, and
a direct ``TorchCudaModel.generate_greedy`` run - not against the route's own
output.

Run: ``python tests/test_ollama_api_atlas170.py`` (prints ``ATLAS-170 PASS``).
"""
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from atlas.api.routes_ollama import OllamaRoutes, create_ollama_server  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402
from atlas.tokenizer.chat_template import format_chat  # noqa: E402
from fixture_helpers import golden_path, load_reference, sha256_file  # noqa: E402

REF = load_reference()
SHARDED = golden_path("sharded_safetensors/model.safetensors.index.json")
MODEL = "golden-llama"
PROMPT_IDS = REF["prompt_ids"]
PROMPT = bytes(PROMPT_IDS).decode("utf-8")  # 5 ASCII control/printable bytes
EXPECTED8 = REF["expected_greedy_next_8"]
EXPECTED_TEXT = bytes(EXPECTED8).decode("utf-8", errors="replace")

_srv = None
_base = ""
_routes = None


def start(max_body=1024 * 1024, device="cpu"):
    routes = OllamaRoutes([{"name": MODEL, "path": str(SHARDED), "family": "llama",
                            "format": "safetensors", "quantization": "F32"}], device=device)
    server = create_ollama_server(routes, "127.0.0.1", 0, max_body_bytes=max_body)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}", routes


def stop(server):
    server.shutdown()
    server.server_close()


def setup_module(module):  # pytest entry point (script mode uses main() below)
    global _srv, _base, _routes
    _srv, _base, _routes = start()


def teardown_module(module):
    global _srv
    if _srv is not None:
        stop(_srv)
        _srv = None


def call(method, path, body=None, raw=None, timeout=60):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(_base + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers.get("Content-Type"), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read()


def jcall(method, path, body=None, **kw):
    st, _, raw = call(method, path, body, **kw)
    return st, json.loads(raw)


def ndjson(path, body):
    st, ctype, raw = call("POST", path, body)
    assert st == 200 and ctype.startswith("application/x-ndjson"), (st, ctype)
    lines = raw.decode("utf-8").split("\n")
    assert lines[-1] == "", "NDJSON must end with a newline"
    return [json.loads(l) for l in lines[:-1]]


def reference_text(prompt_text: str, n: int) -> str:
    """Independent path: TorchCudaModel directly, no HTTP, no route code."""
    src = open_tensor_source(SHARDED)
    try:
        model = TorchCudaModel.from_source(src, device="cpu")
    finally:
        src.close()
    ids = model.generate_greedy(list(prompt_text.encode("utf-8")), n)
    return bytes(ids).decode("utf-8", errors="replace")


# ------------------------------------------------------------------ tests
def test_lists_models():
    st, body = jcall("GET", "/api/tags")
    assert st == 200 and list(body) == ["models"] and len(body["models"]) == 1
    m = body["models"][0]
    assert m["name"] == m["model"] == "golden-llama:latest"
    assert m["size"] > 400_000 and m["digest"].startswith("sha256:") and len(m["digest"]) == 71
    assert m["modified_at"].endswith("Z")
    d = m["details"]
    assert d["format"] == "safetensors" and d["family"] == "llama" and d["quantization_level"] == "F32"
    assert jcall("GET", "/api/version")[1]["version"]


def test_generate_non_streaming_real_text():
    st, r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                            "options": {"num_predict": 8}})
    assert st == 200 and r["done"] is True and r["done_reason"] == "length"
    assert r["model"] == "golden-llama:latest" and r["created_at"].endswith("Z")
    assert r["response"] == EXPECTED_TEXT, (r["response"], EXPECTED_TEXT)
    assert r["response"] == reference_text(PROMPT, 8)
    assert r["eval_count"] == 8 and r["prompt_eval_count"] == 5
    assert r["context"] == PROMPT_IDS + EXPECTED8
    for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration"):
        assert isinstance(r[k], int) and r[k] >= 0, k
    assert r["total_duration"] > 0 and r["eval_duration"] > 0


def test_generate_streaming_ndjson():
    frames = ndjson("/api/generate", {"model": MODEL, "prompt": PROMPT, "options": {"num_predict": 8}})
    assert len(frames) >= 3, "must stream more than one chunk"
    assert all(f["done"] is False for f in frames[:-1]) and frames[-1]["done"] is True
    assert all("response" in f and f["model"] == "golden-llama:latest" for f in frames)
    assert "".join(f["response"] for f in frames) == EXPECTED_TEXT
    last = frames[-1]
    assert last["response"] == "" and last["done_reason"] == "length" and last["eval_count"] == 8
    assert all("eval_count" not in f for f in frames[:-1])


def test_stream_false_equals_stream_true():
    a = "".join(f["response"] for f in ndjson("/api/generate", {"model": MODEL, "prompt": PROMPT,
                                                                 "options": {"num_predict": 12}}))
    b = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                        "options": {"num_predict": 12}})[1]["response"]
    assert a == b and len(a) >= 12


def test_chat_streaming_and_not():
    msgs = [{"role": "user", "content": "hi"}]
    prompt = format_chat("chatml", msgs)
    want = reference_text(prompt, 8)
    st, r = jcall("POST", "/api/chat", {"model": MODEL, "messages": msgs, "stream": False,
                                        "options": {"num_predict": 8}})
    assert st == 200 and r["done"] and r["message"]["role"] == "assistant"
    assert r["message"]["content"] == want and r["eval_count"] == 8
    assert "context" not in r
    frames = ndjson("/api/chat", {"model": MODEL, "messages": msgs, "options": {"num_predict": 8}})
    assert all(f["message"]["role"] == "assistant" for f in frames)
    assert "".join(f["message"]["content"] for f in frames) == want
    assert frames[-1]["done"] and frames[-1]["message"]["content"] == ""


def test_num_predict_and_system():
    for n in (1, 3, 5):
        r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                            "options": {"num_predict": n}})[1]
        assert r["eval_count"] == n
    r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "system": "S", "stream": False,
                                        "options": {"num_predict": 4}})[1]
    assert r["prompt_eval_count"] == len("S\n\nx") and r["response"] == reference_text("S\n\nx", 4)


def test_stop_string_cuts_output():
    full = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                           "options": {"num_predict": 12}})[1]["response"]
    stop = full[3:5]
    idx = full.find(stop)
    r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                        "options": {"num_predict": 12, "stop": [stop]}})[1]
    assert r["done_reason"] == "stop" and r["response"] == full[:idx] and stop not in r["response"]
    streamed = "".join(f["response"] for f in ndjson(
        "/api/generate", {"model": MODEL, "prompt": PROMPT, "options": {"num_predict": 12, "stop": stop}}))
    assert streamed == full[:idx]


def test_sampling_seed_is_deterministic():
    def go(seed):
        return jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                               "options": {"num_predict": 16, "temperature": 1.5,
                                                           "top_k": 40, "seed": seed}})[1]["response"]
    assert go(7) == go(7)
    assert any(go(s) != go(7) for s in (1, 2, 3, 4, 5)), "different seeds should differ somewhere"
    greedy = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                             "options": {"num_predict": 16, "temperature": 0}})[1]["response"]
    assert greedy == reference_text(PROMPT, 16)


def test_name_forms_and_show():
    r = jcall("POST", "/api/generate", {"model": "golden-llama:latest", "prompt": PROMPT, "stream": False,
                                        "options": {"num_predict": 2}})
    assert r[0] == 200
    assert jcall("POST", "/api/generate", {"model": "golden-llama:q4", "prompt": "x"})[0] == 404
    st, s = jcall("POST", "/api/show", {"model": MODEL})
    assert st == 200 and s["details"]["family"] == "llama" and "FROM" in s["modelfile"]
    assert jcall("POST", "/api/show", {"name": "nope"})[0] == 404


def test_empty_prompt_loads_model():
    st, r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": ""})
    assert st == 200 and r["done"] is True and r["done_reason"] == "load" and r["response"] == ""
    st, r = jcall("POST", "/api/chat", {"model": MODEL, "messages": []})
    assert st == 200 and r["done_reason"] == "load" and r["message"]["content"] == ""


def test_error_paths():
    st, r = jcall("POST", "/api/generate", {"model": "nope", "prompt": "x"})
    assert st == 404 and r == {"error": "model 'nope' not found"}
    assert jcall("POST", "/api/generate", {"prompt": "x"}) == (400, {"error": "model is required"})
    assert jcall("POST", "/api/generate", raw=b"{not json")[0] == 400
    assert jcall("POST", "/api/generate", raw=b"[]")[0] == 400
    assert jcall("POST", "/api/generate", raw=b"")[0] == 400
    assert jcall("POST", "/api/generate", raw=b"\xff\xfe")[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": 5})[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "stream": "yes"})[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "options": []})[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "options": {"num_predict": "a"}})[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "options": {"temperature": -1}})[0] == 400
    assert jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x", "options": {"stop": [""]}})[0] == 400
    assert jcall("POST", "/api/chat", {"model": MODEL, "messages": "hi"})[0] == 400
    st, r = jcall("POST", "/api/chat", {"model": MODEL, "messages": [{"role": "robot", "content": "x"}]})
    assert st == 400 and "unsupported role" in r["error"]
    assert jcall("GET", "/api/generate")[0] == 405
    assert jcall("GET", "/api/nope")[0] == 404
    assert jcall("POST", "/api/tags", {})[0] == 404
    # prompt token outside the 256 vocab cannot happen with byte tokenizer; unicode still works:
    st, r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": "héllo 世", "stream": False,
                                            "options": {"num_predict": 2}})
    assert st == 200 and r["prompt_eval_count"] == len("héllo 世".encode("utf-8"))


def test_existing_endpoints_unchanged():
    st, h = jcall("GET", "/health")
    assert st == 200 and h["state"] == "READY"
    assert jcall("GET", "/ready")[0] == 200
    st, _, raw = call("GET", "/metrics")
    text = raw.decode()
    assert st == 200 and 'route="/api/generate"' in text and 'route="/api/tags"' in text
    assert jcall("POST", "/v1/models", {})[0] == 405  # non-/api POST still rejected by stock handler


def test_oversize_body_413():
    server, base, _ = start(max_body=2048)
    global _base
    old, _base = _base, base
    try:
        st, r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": "x" * 5000})
        assert st == 413 and "payload" in r["error"]
        assert jcall("GET", "/api/tags")[0] == 200
    finally:
        _base = old
        stop(server)


def test_client_disconnect_mid_stream_does_not_wedge_server():
    host, port = _srv.server_address[:2]
    body = json.dumps({"model": MODEL, "prompt": PROMPT, "options": {"num_predict": 300}}).encode()
    s = socket.create_connection((host, port), timeout=30)
    s.sendall(b"POST /api/generate HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
              + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    got = b""
    while b"\n{" not in got and len(got) < 100000:
        chunk = s.recv(4096)
        if not chunk:
            break
        got += chunk
    assert b'"response"' in got
    s.close()  # hang up mid-stream
    t0 = time.time()
    st, r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                            "options": {"num_predict": 2}}, timeout=60)
    assert st == 200 and r["done"] and time.time() - t0 < 60


def test_concurrent_clients_get_consistent_text():
    results, errs = [], []

    def worker():
        try:
            results.append(jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                                           "options": {"num_predict": 8}})[1]["response"])
        except Exception as exc:  # noqa: BLE001
            errs.append(repr(exc))
    ts = [threading.Thread(target=worker) for _ in range(6)]
    [t.start() for t in ts]
    [t.join(120) for t in ts]
    assert not errs and results == [EXPECTED_TEXT] * 6, (errs, results)


def test_gpu_engine_matches_cpu_text():
    if not torch.cuda.is_available():
        print("  (skipped: no CUDA)")
        return
    server, base, _ = start(device="cuda:0")
    global _base
    old, _base = _base, base
    try:
        r = jcall("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                            "options": {"num_predict": 8}})[1]
        assert r["response"] == EXPECTED_TEXT, r
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("  (skipped: GPU full)")
            return
        raise
    finally:
        _base = old
        stop(server)


def test_fixture_not_modified():
    assert sha256_file(golden_path("single_safetensors/model.safetensors")) == REF["single_safetensors_sha256"]


TESTS = [test_lists_models, test_generate_non_streaming_real_text, test_generate_streaming_ndjson,
         test_stream_false_equals_stream_true, test_chat_streaming_and_not, test_num_predict_and_system,
         test_stop_string_cuts_output, test_sampling_seed_is_deterministic, test_name_forms_and_show,
         test_empty_prompt_loads_model, test_error_paths, test_existing_endpoints_unchanged,
         test_oversize_body_413, test_client_disconnect_mid_stream_does_not_wedge_server,
         test_concurrent_clients_get_consistent_text, test_gpu_engine_matches_cpu_text,
         test_fixture_not_modified]


def main() -> int:
    global _srv, _base, _routes
    _srv, _base, _routes = start()
    fails = 0
    try:
        for fn in TESTS:
            try:
                fn()
                print("ok  ", fn.__name__)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                print("FAIL", fn.__name__, repr(exc))
    finally:
        stop(_srv)
    if fails:
        print(f"{fails} failed")
        return 1
    print("ATLAS-170 PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
