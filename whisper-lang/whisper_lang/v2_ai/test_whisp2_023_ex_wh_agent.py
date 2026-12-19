import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from whisper_lang.v2_ai.ex_wh_agent import run_review
from whisper_lang.vm.full_runtime import WhisperRuntimeError


@pytest.fixture
def atlas(monkeypatch):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(payload)
            prompt = payload["messages"][0]["content"]
            status = 200
            if prompt.startswith("Improve clarity"):
                message = "Shorten the opening."
            elif prompt.startswith("Flag unsupported"):
                status = 503 if payload["model"] == "broken" else 200
                message = "No supporting reference."
            else:
                message = "Shorten the opening and supply a reference."
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": message}}]}).encode())

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
    thread.start()
    monkeypatch.setenv("WHISPER_ATLAS_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        yield calls
    finally:
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()


def test_real_whisper_program_applies_personas_and_synthesizes_their_outputs(atlas):
    text = "This passage is very long."
    result = run_review("tiny", text)
    reviews = [["Editor", "Shorten the opening."], ["Reviewer", "No supporting reference."]]
    assert result == {"reviews": reviews, "summary": "Shorten the opening and supply a reference."}
    prompts = [payload["messages"][0]["content"] for payload in atlas]
    assert [json.loads(prompt.rsplit("\n", 1)[-1]) for prompt in prompts] == [
        ["Editor", text], ["Reviewer", text], [text, reviews],
    ]


def test_review_failure_prevents_synthesis_and_tool_declarations_are_rejected(atlas, tmp_path):
    with pytest.raises(WhisperRuntimeError, match="HTTP 503"):
        run_review("broken", "Draft.")
    assert len(atlas) == 2
    source = Path(__file__).with_name("multi_persona.wh").read_text(encoding="utf-8")
    custom = tmp_path / "custom.wh"
    custom.write_text(source.replace("agent Editor:\n", "agent Editor:\n    tools: [search]\n"), encoding="utf-8")
    with pytest.raises(ValueError, match="permits no tool bindings"):
        run_review("tiny", "Draft.", path=custom)
    assert len(atlas) == 2
