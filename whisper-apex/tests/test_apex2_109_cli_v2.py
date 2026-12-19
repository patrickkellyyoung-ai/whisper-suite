"""Tests for the APEX v2.0 CLI subcommands (APEX2-109-R2)."""

import io
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "apex", "multimodal"))

import cli_v2 as cli  # noqa: E402


class FakeTransport:
    def __init__(self, get_responses=None, post_responses=None):
        self.gets = []
        self.posts = []
        self.get_responses = list(get_responses or [])
        self.post_responses = list(post_responses or [])

    def get(self, path):
        self.gets.append(path)
        item = self.get_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def post(self, path, payload):
        self.posts.append((path, payload))
        item = self.post_responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def invoke(argv, transport):
    out, err = io.StringIO(), io.StringIO()
    seen_bases = []

    def factory(base):
        seen_bases.append(base)
        return transport

    code = cli.run_cli(argv, transport_factory=factory, out=out, err=err)
    return code, out.getvalue(), err.getvalue(), seen_bases


# ---- helpers -----------------------------------------------------------------

def test_build_chat_payload_without_system():
    p = cli.build_chat_payload("hello", "m1")
    assert p == {"model": "m1", "messages": [{"role": "user", "content": "hello"}], "stream": False}


def test_build_chat_payload_with_system():
    p = cli.build_chat_payload("hello", "m1", "be brief")
    assert p["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "hello"},
    ]


def test_build_chat_payload_rejects_empty_prompt():
    with pytest.raises(cli.CliError):
        cli.build_chat_payload("   ")


def test_extract_text_from_variants():
    assert cli.extract_text("plain") == "plain"
    assert cli.extract_text({"content": "simple"}) == "simple"
    assert cli.extract_text({"choices": [{"message": {"content": "openai"}}]}) == "openai"
    assert cli.extract_text({"choices": [{"text": "legacy"}]}) == "legacy"
    with pytest.raises(cli.CliError):
        cli.extract_text({"unexpected": 1})
    with pytest.raises(cli.CliError):
        cli.extract_text(42)


def test_default_port_reads_env(monkeypatch):
    monkeypatch.setenv("WHISPER_ATLAS_PORT", "19001")
    assert cli.default_port() == 19001
    monkeypatch.setenv("WHISPER_ATLAS_PORT", "garbage")
    assert cli.default_port() == cli.DEFAULT_PORT
    monkeypatch.setenv("WHISPER_ATLAS_PORT", "99999")
    assert cli.default_port() == cli.DEFAULT_PORT
    monkeypatch.delenv("WHISPER_ATLAS_PORT", raising=False)
    assert cli.default_port() == cli.DEFAULT_PORT


def test_parser_requires_subcommand(capsys):
    out, err = io.StringIO(), io.StringIO()
    code = cli.run_cli([], transport_factory=lambda base: FakeTransport(), out=out, err=err)
    assert code == 2
    captured = capsys.readouterr()
    assert "usage" in captured.err.lower() or "required" in captured.err.lower()


# ---- chat --------------------------------------------------------------------

def test_chat_posts_payload_and_prints_content():
    t = FakeTransport(post_responses=[{"content": "Hi there!"}])
    code, out, err, bases = invoke(["chat", "hello", "world", "--model", "qwen"], t)
    assert code == 0
    assert out.strip() == "Hi there!"
    assert err == ""
    assert bases == [f"http://127.0.0.1:{cli.DEFAULT_PORT}"]
    path, payload = t.posts[0]
    assert path == cli.CHAT_PATH
    assert payload == {
        "model": "qwen",
        "messages": [{"role": "user", "content": "hello world"}],
        "stream": False,
    }


def test_chat_supports_system_flag_and_json_output():
    t = FakeTransport(post_responses=[{"choices": [{"message": {"content": "yo"}}]}])
    code, out, _, _ = invoke(
        ["chat", "hi", "--system", "terse", "--port", "19001", "--json"], t
    )
    assert code == 0
    assert json.loads(out)["choices"][0]["message"]["content"] == "yo"
    assert t.posts[0][1]["messages"][0] == {"role": "system", "content": "terse"}


def test_chat_transport_error_returns_2_with_message():
    t = FakeTransport(post_responses=[cli.TransportError("connection refused")])
    code, out, err, _ = invoke(["chat", "hi"], t)
    assert code == 2
    assert out == ""
    assert "connection refused" in err


def test_chat_bad_response_shape_returns_2():
    t = FakeTransport(post_responses=[{"weird": True}])
    code, _, err, _ = invoke(["chat", "hi"], t)
    assert code == 2
    assert "unexpected chat response shape" in err


# ---- run ---------------------------------------------------------------------

def test_run_posts_task_and_prints_steps_and_result():
    t = FakeTransport(post_responses=[{
        "ok": True,
        "result": "README summarised",
        "steps": ["read README.md", "summarise"],
    }])
    code, out, err, _ = invoke(["run", "summarise", "README.md", "--max-steps", "4"], t)
    assert code == 0
    assert err == ""
    assert "[1] read README.md" in out
    assert "[2] summarise" in out
    assert "README summarised" in out
    path, payload = t.posts[0]
    assert path == cli.RUN_PATH
    assert payload == {"task": "summarise README.md", "model": cli.DEFAULT_MODEL, "max_steps": 4}


def test_run_json_output_and_failure_exit_code():
    t = FakeTransport(post_responses=[
        {"ok": True, "result": "done"},
        {"ok": False, "error": "model not loaded"},
    ])
    code, out, _, _ = invoke(["run", "do it", "--json"], t)
    assert code == 0
    assert json.loads(out)["result"] == "done"
    code, out, err, _ = invoke(["run", "do it"], t)
    assert code == 1
    assert "model not loaded" in err


def test_run_rejects_bad_max_steps():
    t = FakeTransport()
    code, _, err, _ = invoke(["run", "x", "--max-steps", "0"], t)
    assert code == 2
    assert "max_steps" in err
    assert t.posts == []


def test_run_json_failure_still_returns_1():
    t = FakeTransport(post_responses=[{"ok": False, "error": "nope"}])
    code, out, _, _ = invoke(["run", "x", "--json"], t)
    assert code == 1
    assert json.loads(out)["ok"] is False


def test_run_rejects_non_mapping_response():
    t = FakeTransport(post_responses=[["not", "a", "mapping"]])
    code, _, err, _ = invoke(["run", "x"], t)
    assert code == 2
    assert "unexpected run response" in err


# ---- mcp ---------------------------------------------------------------------

def test_mcp_list_is_default_and_formats_tools():
    t = FakeTransport(get_responses=[{
        "tools": [
            {"name": "read_file", "description": "Read a file"},
            {"name": "list_dir"},
        ]
    }])
    code, out, err, _ = invoke(["mcp"], t)
    assert code == 0
    assert err == ""
    assert t.gets == [cli.MCP_TOOLS_PATH]
    assert "read_file: Read a file" in out
    assert "list_dir" in out


def test_mcp_list_json_output_and_bare_list_shape():
    t = FakeTransport(get_responses=[[{"name": "search", "description": "Find text"}]])
    code, out, _, _ = invoke(["mcp", "--list", "--json"], t)
    assert code == 0
    assert json.loads(out)[0]["name"] == "search"


def test_mcp_list_empty_and_bad_shape():
    t = FakeTransport(get_responses=[{"tools": []}, {"tools": "nope"}])
    code, out, _, _ = invoke(["mcp", "--list"], t)
    assert code == 0
    assert "no MCP tools available" in out
    code, _, err, _ = invoke(["mcp", "--list"], t)
    assert code == 2
    assert "unexpected MCP tools response" in err


def test_mcp_call_posts_tool_and_args():
    t = FakeTransport(post_responses=[{"ok": True, "result": "file body"}])
    code, out, err, _ = invoke(
        ["mcp", "--call", "read_file", "--args", '{"path": "README.md"}'], t
    )
    assert code == 0
    assert out.strip() == "file body"
    assert err == ""
    path, payload = t.posts[0]
    assert path == cli.MCP_CALL_PATH
    assert payload == {"tool": "read_file", "arguments": {"path": "README.md"}}


def test_mcp_call_rejects_non_object_args():
    t = FakeTransport()
    code, _, err, _ = invoke(["mcp", "--call", "x", "--args", "[1, 2]"], t)
    assert code == 2
    assert "JSON object" in err
    assert t.posts == []


def test_mcp_call_rejects_invalid_json_args():
    t = FakeTransport()
    code, _, err, _ = invoke(["mcp", "--call", "x", "--args", "{bad"], t)
    assert code == 2
    assert "valid JSON" in err


def test_mcp_call_server_error_returns_1():
    t = FakeTransport(post_responses=[{"ok": False, "error": "tool crashed"}])
    code, _, err, _ = invoke(["mcp", "--call", "x"], t)
    assert code == 1
    assert "tool crashed" in err


def test_mcp_call_json_mode_returns_1_on_failure():
    t = FakeTransport(post_responses=[{"ok": False, "error": "tool crashed"}])
    code, out, _, _ = invoke(["mcp", "--call", "x", "--json"], t)
    assert code == 1
    assert json.loads(out)["error"] == "tool crashed"
    assert t.posts[0][1] == {"tool": "x", "arguments": {}}


def test_mcp_list_and_call_mutually_exclusive():
    out, err = io.StringIO(), io.StringIO()
    code = cli.run_cli(
        ["mcp", "--list", "--call", "x"],
        transport_factory=lambda base: FakeTransport(),
        out=out, err=err,
    )
    assert code == 2


# ---- doctor ------------------------------------------------------------------

def test_doctor_all_ok(monkeypatch):
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    t = FakeTransport(get_responses=[{"status": "ok", "model": "qwen", "port": 18950}])
    code, out, err, _ = invoke(["doctor"], t)
    assert code == 0
    assert "[OK] atlas_health" in out
    assert "all checks passed" in out


def test_doctor_unreachable_server_fails_with_exit_1():
    t = FakeTransport(get_responses=[cli.TransportError("cannot reach server")])
    code, out, _, _ = invoke(["doctor"], t)
    assert code == 1
    assert "[FAIL] atlas_health" in out
    assert "cannot reach server" in out


def test_doctor_degraded_status_is_warn_not_fail():
    t = FakeTransport(get_responses=[{"status": "loading"}])
    code, out, _, _ = invoke(["doctor", "--json"], t)
    payload = json.loads(out)
    assert code == 0
    assert payload["ok"] is True
    health = [c for c in payload["checks"] if c["name"] == "atlas_health"][0]
    assert health["status"] == "warn"


def test_doctor_checks_model_file(tmp_path):
    model = tmp_path / "qwen.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 100)
    t = FakeTransport(get_responses=[{"status": "ok"}])
    code, out, _, _ = invoke(["doctor", "--model", str(model)], t)
    assert code == 0
    assert "[OK] model_file" in out
    assert "qwen.gguf" in out


def test_doctor_missing_model_file_fails(tmp_path):
    missing = tmp_path / "missing.gguf"
    t = FakeTransport(get_responses=[{"status": "ok"}])
    code, out, _, _ = invoke(["doctor", "--model", str(missing), "--json"], t)
    assert code == 1
    payload = json.loads(out)
    assert payload["ok"] is False
    details = {c["name"]: c for c in payload["checks"]}
    assert details["model_file"]["status"] == "fail"


def test_doctor_rejects_bad_port():
    t = FakeTransport()
    code, _, err, bases = invoke(["doctor", "--port", "70000"], t)
    assert code == 2
    assert "port" in err
    assert bases == []


# ---- http transport (offline checks) -----------------------------------------

def test_http_transport_rejects_unreachable_host_fast():
    tr = cli.HttpTransport("http://127.0.0.1:9", timeout=0.2)
    with pytest.raises(cli.TransportError):
        tr.get("/v1/atlas/health")


def test_http_transport_base_url_trimmed():
    tr = cli.HttpTransport("http://127.0.0.1:18950/")
    assert tr.base_url == "http://127.0.0.1:18950"


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("APEX2-109-R2 PASS")
    raise SystemExit(code)
