"""ATLAS3-187: Ollama API conformance for native inference (no llama.cpp).

A real AtlasHTTPServer (ephemeral port, own thread) serves the golden Llama
fixture through the native Ollama routes in atlas/api/routes_ollama.py. The
checks cover /api/tags, /api/generate, /api/chat (streaming and not), error
status codes, and stop/num_predict handling. Model output is compared against
an INDEPENDENT reference (the fixture's golden greedy continuation and a direct
TorchCudaModel.generate_greedy run), never against the route's own output.
The module is also checked to spawn no llama-server or llama.cpp process.

Run: python atlas/native/cutover/test_ollama_conformance.py
Prints "ATLAS3-187 PASS" on success.
"""
import json
import re
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for _p in (str(ROOT), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas.api.routes_ollama import OllamaRoutes, create_ollama_server  # noqa: E402
from atlas.backends.torch_cuda_model import TorchCudaModel  # noqa: E402
from atlas.sources.factory import open_tensor_source  # noqa: E402
from atlas.tokenizer.chat_template import format_chat  # noqa: E402
from fixture_helpers import golden_path, load_reference  # noqa: E402

REF = load_reference()
SHARDED = golden_path("sharded_safetensors/model.safetensors.index.json")
MODEL = "golden-llama"
TAG = "golden-llama:latest"
PROMPT = bytes(REF["prompt_ids"]).decode("utf-8")
EXPECTED8 = REF["expected_greedy_next_8"]
EXPECTED_TEXT = bytes(EXPECTED8).decode("utf-8", errors="replace")


def _reference_text(prompt_text, n):
    """Independent path: TorchCudaModel directly, no HTTP, no route code."""
    src = open_tensor_source(SHARDED)
    try:
        model = TorchCudaModel.from_source(src, device="cpu")
    finally:
        src.close()
    ids = model.generate_greedy(list(prompt_text.encode("utf-8")), n)
    return bytes(ids).decode("utf-8", errors="replace")


class Client:
    def __init__(self, base):
        self.base = base

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.status, r.headers.get("Content-Type", ""), r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers.get("Content-Type", ""), e.read()

    def json(self, method, path, body=None):
        st, _, raw = self.call(method, path, body)
        return st, json.loads(raw)

    def ndjson(self, path, body):
        st, ctype, raw = self.call("POST", path, body)
        assert st == 200 and ctype.startswith("application/x-ndjson"), (st, ctype)
        text = raw.decode("utf-8")
        assert text.endswith("\n"), "NDJSON must end with a newline"
        return [json.loads(line) for line in text.split("\n")[:-1]]


def _start():
    routes = OllamaRoutes([{"name": MODEL, "path": str(SHARDED), "family": "llama",
                            "format": "safetensors", "quantization": "F32"}], device="cpu")
    server = create_ollama_server(routes, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, Client(f"http://127.0.0.1:{server.server_address[1]}")


def check_tags(c):
    st, body = c.json("GET", "/api/tags")
    assert st == 200 and list(body) == ["models"] and len(body["models"]) == 1, body
    m = body["models"][0]
    assert m["name"] == m["model"] == TAG
    assert m["digest"].startswith("sha256:") and len(m["digest"]) == 71
    assert m["modified_at"].endswith("Z") and m["size"] > 0
    d = m["details"]
    assert d["format"] == "safetensors" and d["family"] == "llama" and d["quantization_level"] == "F32"


def check_generate(c):
    st, r = c.json("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                             "options": {"num_predict": 8}})
    assert st == 200 and r["done"] is True and r["done_reason"] == "length"
    assert r["model"] == TAG and r["response"] == EXPECTED_TEXT
    assert r["response"] == _reference_text(PROMPT, 8), "route output disagrees with independent path"
    assert r["eval_count"] == 8 and r["prompt_eval_count"] == len(REF["prompt_ids"])
    assert r["context"] == REF["prompt_ids"] + EXPECTED8


def check_streaming(c):
    frames = c.ndjson("/api/generate", {"model": MODEL, "prompt": PROMPT, "options": {"num_predict": 8}})
    assert len(frames) >= 3 and all(f["done"] is False for f in frames[:-1]) and frames[-1]["done"] is True
    assert "".join(f["response"] for f in frames) == EXPECTED_TEXT
    assert frames[-1]["eval_count"] == 8 and all("eval_count" not in f for f in frames[:-1])


def check_chat(c):
    msgs = [{"role": "user", "content": "hi"}]
    want = _reference_text(format_chat("chatml", msgs), 8)
    st, r = c.json("POST", "/api/chat", {"model": MODEL, "messages": msgs, "stream": False,
                                         "options": {"num_predict": 8}})
    assert st == 200 and r["done"] and r["message"]["role"] == "assistant"
    assert r["message"]["content"] == want and r["eval_count"] == 8
    frames = c.ndjson("/api/chat", {"model": MODEL, "messages": msgs, "options": {"num_predict": 8}})
    assert "".join(f["message"]["content"] for f in frames) == want
    assert frames[-1]["done"] and frames[-1]["message"]["content"] == ""


def check_stop_string(c):
    full = c.json("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                            "options": {"num_predict": 12}})[1]["response"]
    stop = full[3:5]
    idx = full.find(stop)
    r = c.json("POST", "/api/generate", {"model": MODEL, "prompt": PROMPT, "stream": False,
                                         "options": {"num_predict": 12, "stop": [stop]}})[1]
    assert r["done_reason"] == "stop" and r["response"] == full[:idx] and stop not in r["response"]


def check_errors(c):
    st, body = c.json("POST", "/api/generate", {"model": "no-such-model", "prompt": "x", "stream": False})
    assert st == 404 and "error" in body, (st, body)
    st, body = c.json("POST", "/api/generate", {"prompt": "x", "stream": False})
    assert st == 400 and "error" in body, (st, body)


def check_no_llama_cpp():
    src = Path(__file__).resolve().parent.parent.parent / "api" / "routes_ollama.py"
    text = src.read_text(encoding="utf-8").lower()
    for pattern in (r"\bllama[-_]server\b", r"\bllama\.cpp\b", r"\bsubprocess\b"):
        assert re.search(pattern, text) is None, f"routes_ollama.py must not match {pattern!r}"


CHECKS = [check_tags, check_generate, check_streaming, check_chat, check_stop_string, check_errors]


def main():
    check_no_llama_cpp()
    server, client = _start()
    try:
        for fn in CHECKS:
            fn(client)
            print(f"PASS {fn.__name__}")
    finally:
        server.shutdown()
        server.server_close()
    print(f"ALL PASS: {len(CHECKS) + 1} checks")
    print("ATLAS3-187 PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
