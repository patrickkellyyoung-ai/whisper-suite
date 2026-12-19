"""Explicit offline model fixtures, real Whisper tools/SQLite and local HTTP CLI."""
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from scripts.run_research_agent import ResearchAgentError, local_endpoint, local_runtime, run_research
from whisper_lang.ai.ask_runtime import AskRuntime
from whisper_lang.ai.mock_provider import MockProvider
from whisper_lang.stdlib.kv_lib import KVStore


def _offline_policy(request):
    history = request["history"]
    turns = [turn for turn in history if turn["role"] == "tool"]
    if not turns:
        return {"tool": "remember_note", "args": {"key": "research:demo", "value": history[1]["content"]}}
    if len(turns) == 1:
        return {"tool": "recall_note", "args": {"key": "research:demo"}}
    return {"final": turns[-1]["content"]}


def _mock_runtime(policy=_offline_policy):
    provider = MockProvider(seed="research-ci")

    def handler(prompt, options):
        response = json.dumps(policy(json.loads(prompt)))
        provider.set_script({prompt: response})
        return provider.handler(prompt, options)

    return provider, AskRuntime(handler=handler, model="explicit-scripted-ci")


def test_existing_mock_provider_runs_real_whisper_tools_and_durable_kv(tmp_path):
    database = tmp_path / "notes.db"
    question = "Measured seed growth: 12 samples, \u03bb-labelled control."
    provider, runtime = _mock_runtime()
    assert run_research(database, question, runtime) == question
    assert len(provider.calls) == 3
    prompts = [json.loads(call.prompt) for call in provider.calls]
    schemas = {schema["name"]: schema for schema in prompts[0]["tools"]}
    assert schemas["remember_note"]["parameters"]["required"] == ["key", "value"]
    assert schemas["recall_note"]["parameters"]["required"] == ["key"]
    assert schemas["remember_note"]["parameters"]["properties"]["value"] == {"type": "string"}
    assert [turn["tool_name"] for turn in prompts[-1]["history"] if turn["role"] == "tool"] == [
        "remember_note", "recall_note"]
    with KVStore(database) as reopened:
        assert reopened.get("research:demo") == question
    print(f"RESEARCH_AGENT_OFFLINE_WORKFLOW_OK model_calls={len(provider.calls)} persisted_notes=1")


def test_bad_model_responses_arguments_and_namespace_never_write_notes(tmp_path):
    database = tmp_path / "bad.db"
    responses = [
        ("not json", "INVALID_MODEL_RESPONSE"),
        ('{"final":""}', "INVALID_MODEL_RESPONSE"),
        ('{"tool":"shell","args":{}}', "UNKNOWN_TOOL"),
        ('{"tool":"remember_note","args":{"key":"research:x"}}', "INVALID_ARGUMENTS"),
        ('{"tool":"remember_note","args":{"key":"research:x","value":3}}', "INVALID_ARGUMENTS"),
        ('{"tool":"remember_note","args":{"key":"outside","value":"data"}}', "INVALID_NAMESPACE"),
    ]
    for response, code in responses:
        runtime = AskRuntime(handler=lambda prompt, options: response)
        with pytest.raises(ResearchAgentError) as caught:
            run_research(database, "test note", runtime)
        assert caught.value.code == code
        with KVStore(database) as reopened:
            assert reopened.keys() == []
    provider = MockProvider()
    provider.fail_next(RuntimeError("provider unavailable"))
    with pytest.raises(ResearchAgentError) as caught:
        run_research(database, "test note", AskRuntime(handler=provider.handler))
    assert caught.value.code == "MODEL_FAILED"


def test_missing_note_and_bounded_tool_loop_fail_explicitly(tmp_path):
    database = tmp_path / "loop.db"
    provider, runtime = _mock_runtime(
        lambda request: {"tool": "recall_note", "args": {"key": "research:absent"}})
    with pytest.raises(ResearchAgentError) as caught:
        run_research(database, "retrieve", runtime)
    assert caught.value.code == "MISSING_NOTE" and len(provider.calls) == 1
    with KVStore(database) as store:
        store.put("research:absent", "existing note")
    provider.reset()
    with pytest.raises(RuntimeError, match="exceeded max_steps=3"):
        run_research(database, "retrieve", runtime, max_steps=3)
    assert len(provider.calls) == 3
    with KVStore(database) as reopened:
        assert reopened.get("research:absent") == "existing note"


def test_actual_local_http_transport_and_subprocess_cli_persist_whisper_note(tmp_path):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            if self.path == "/redirect":
                self.send_response(307)
                self.send_header("Location", "/ask")
                self.end_headers()
                return
            response = json.dumps({"text": json.dumps(_offline_policy(json.loads(request["prompt"])))}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    database = tmp_path / "http.db"
    root = Path(__file__).resolve().parents[2]
    try:
        assert thread.is_alive()
        completed = subprocess.run([
            sys.executable, str(root / "scripts" / "run_research_agent.py"),
            "--database", str(database), "--endpoint", f"http://127.0.0.1:{server.server_port}/ask",
            "--question", "HTTP fixture note: 7 actual samples", "--model", "explicit-http-fixture",
        ], cwd=root, capture_output=True, text=True, timeout=15)
        assert completed.returncode == 0, completed.stderr
        assert json.loads(completed.stdout)["answer"] == "HTTP fixture note: 7 actual samples"
        assert len(requests) == 3
        assert all(request["model"] == "explicit-http-fixture" for request in requests)
        with KVStore(database) as reopened:
            assert reopened.get("research:demo") == "HTTP fixture note: 7 actual samples"
        with pytest.raises(ResearchAgentError, match="redirects are refused"):
            run_research(database, "refuse redirect", local_runtime(
                f"http://127.0.0.1:{server.server_port}/redirect"))
        assert len(requests) == 4
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
    assert not thread.is_alive()


def test_external_endpoints_and_invalid_questions_are_rejected_without_fallback(tmp_path):
    for endpoint in ("https://example.org/ask", "http://user:pass@127.0.0.1/ask", "file://localhost/ask"):
        with pytest.raises(ResearchAgentError) as caught:
            local_endpoint(endpoint)
        assert caught.value.code == "INVALID_ENDPOINT"
    provider, runtime = _mock_runtime()
    for question in ("", " " * 5, "x" * 4097):
        with pytest.raises(ResearchAgentError):
            run_research(tmp_path / "never-created.db", question, runtime)
    assert provider.calls == [] and not (tmp_path / "never-created.db").exists()


def main() -> int:
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("WHISP_469_TESTS_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
