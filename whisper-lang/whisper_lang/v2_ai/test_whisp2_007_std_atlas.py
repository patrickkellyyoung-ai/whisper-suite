import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from whisper_lang.v2_ai.std_atlas import AtlasInferenceError, infer
from whisper_lang.vm.full_runtime import run_whisper_program


@pytest.fixture
def atlas_server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            model = payload["model"]
            status = 503 if model == "busy" else 200
            content = None if model == "not-text" else "reply:" + payload["messages"][0]["content"]
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": content}}]}).encode())

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        worker.join(timeout=3)
        server.server_close()


def test_native_whisper_import_sends_real_chat_request(atlas_server, monkeypatch):
    url, requests = atlas_server
    monkeypatch.setenv("WHISPER_ATLAS_URL", url)
    result, _, _ = run_whisper_program('import atlas\nfn main():\n    return atlas.infer("tiny", "hello")\n')
    assert result == "reply:hello"
    assert requests == [("/v1/chat/completions", {
        "model": "tiny", "messages": [{"role": "user", "content": "hello"}], "stream": False,
    })]


def test_http_and_nontext_errors_are_not_returned_as_completions(atlas_server):
    url, _ = atlas_server
    with pytest.raises(AtlasInferenceError, match="HTTP 503"):
        infer("busy", "hello", base_url=url)
    with pytest.raises(AtlasInferenceError, match="content is not text"):
        infer("not-text", "hello", base_url=url)


def test_invalid_inputs_never_contact_server(atlas_server):
    url, requests = atlas_server
    with pytest.raises(ValueError, match="model must be"):
        infer("   ", "hello", base_url=url)
    with pytest.raises(ValueError, match="timeout must be"):
        infer("tiny", "hello", base_url=url, timeout=float("nan"))
    assert requests == []
