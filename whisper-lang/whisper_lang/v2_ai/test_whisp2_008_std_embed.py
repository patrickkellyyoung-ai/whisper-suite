import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from whisper_lang.v2_ai.std_atlas import AtlasInferenceError
from whisper_lang.v2_ai.std_embed import embed
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture(scope="module")
def embed_server():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            kind = payload["input"]
            values = {
                "bool": [True], "nonfinite": [float("inf")], "empty": [], "bad-index": [1.0],
            }.get(kind, [1, -0.5, 0.125])
            row = {"index": 1 if kind == "bad-index" else 0, "embedding": values}
            result = {"data": [row, row] if kind == "multi" else [row]}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", calls
    finally:
        server.shutdown()
        worker.join(timeout=3)
        server.server_close()


def test_native_whisper_embedding_returns_real_vector(embed_server, monkeypatch):
    url, calls = embed_server
    monkeypatch.setenv("WHISPER_ATLAS_URL", url)
    result, _, _ = run_whisper_program('import atlas\nfn main():\n    return atlas.embed("small", "hello")\n')
    assert result == [1.0, -0.5, 0.125] and all(type(value) is float for value in result)
    assert calls[-1] == ("/v1/embeddings", {
        "model": "small", "input": "hello", "encoding_format": "float",
    })


@pytest.mark.parametrize(("value", "message"), [
    ("bool", "nonnumeric"), ("nonfinite", "nonfinite"), ("empty", "nonempty vector"),
    ("bad-index", "index must be zero"), ("multi", "must contain one embedding"),
])
def test_invalid_vectors_are_rejected(embed_server, value, message):
    url, _ = embed_server
    with pytest.raises(AtlasInferenceError, match=message):
        embed("small", value, base_url=url)
