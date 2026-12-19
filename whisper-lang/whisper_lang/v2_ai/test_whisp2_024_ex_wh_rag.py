import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from whisper_lang.v2_ai.ex_wh_rag import main, run_search
from whisper_lang.vm.full_runtime import WhisperRuntimeError


@pytest.fixture(scope="module")
def atlas():
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append((self.path, payload))
            if self.path == "/v1/embeddings":
                vector = {
                    "gpu tools": [1, 0], "compile shaders": [3, 0], "graphics memory": [0.8, 0.6],
                    "kitchen utensils": [0, 1], "dimension mismatch": [1, 0, 0],
                }[payload["input"]]
                result = {"data": [{"index": 0, "embedding": vector}]}
            else:
                result = {"choices": [{"message": {"content": "Use the shader compiler [shader]."}}]}
            self.send_response(200)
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


def test_cli_ranks_by_cosine_and_sends_only_selected_excerpts(atlas, tmp_path, monkeypatch, capsys):
    url, calls = atlas
    monkeypatch.setenv("WHISPER_ATLAS_URL", url)
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps([
        {"id": "cooks", "text": "kitchen utensils"},
        {"id": "memory", "text": "graphics memory"},
        {"id": "shader", "text": "compile shaders"},
    ]), encoding="utf-8")
    assert main([str(corpus), "gpu tools", "--model", "embed", "--top", "2", "--answer-model", "chat"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [row["id"] for row in result["hits"]] == ["shader", "memory"]
    assert [row["score"] for row in result["hits"]] == pytest.approx([1.0, 0.8])
    assert result["answer"] == "Use the shader compiler [shader]."
    path, request = calls[-1]
    assert path == "/v1/chat/completions" and request["model"] == "chat"
    prompt = request["messages"][0]["content"].split("\n", 1)[1]
    assert json.loads(prompt) == {"question": "gpu tools", "excerpts": result["hits"]}


def test_search_rejects_mismatched_embedding_dimensions(atlas, tmp_path, monkeypatch):
    url, _ = atlas
    monkeypatch.setenv("WHISPER_ATLAS_URL", url)
    corpus = tmp_path / "corpus.json"
    corpus.write_text('[{"id": "bad", "text": "dimension mismatch"}]', encoding="utf-8")
    with pytest.raises(WhisperRuntimeError, match="incompatible embedding dimensions"):
        run_search(corpus, "gpu tools", "embed")
