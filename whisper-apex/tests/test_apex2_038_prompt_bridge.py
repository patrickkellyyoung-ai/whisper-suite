"""Tests for APEX2-038-R2: MCP prompts/list and prompts/get template bridge."""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from apex.mcp_client.prompt_bridge import (  # noqa: E402
    ERR_BAD_ARG,
    ERR_MISSING_ARG,
    ERR_NO_CAPABILITY,
    ERR_PROTOCOL,
    ERR_UNKNOWN_PROMPT,
    PromptBridge,
    PromptBridgeError,
)

REVIEW = {
    "name": "code_review",
    "description": "Review a diff",
    "arguments": [
        {"name": "language", "description": "lang", "required": True},
        {"name": "focus", "description": "area", "required": False},
    ],
}


class FakeServer:
    """In-memory MCP prompts server. Records every request it receives."""

    def __init__(self, prompts=None, pages=None):
        self.prompts = prompts if prompts is not None else [REVIEW]
        self.pages = pages
        self.calls = []

    def __call__(self, method, params):
        self.calls.append((method, params))
        if method == "prompts/list":
            if self.pages is not None:
                idx = int(params.get("cursor", "0"))
                page = self.pages[idx]
                nxt = str(idx + 1) if idx + 1 < len(self.pages) else None
                return {"prompts": page, "nextCursor": nxt}
            return {"prompts": self.prompts}
        if method == "prompts/get":
            if params["name"] != "code_review":
                raise PromptBridgeError(ERR_PROTOCOL, "server: unknown prompt")
            lang = params["arguments"]["language"]
            return {
                "description": "Review a diff",
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": f"Review this {lang} diff."}},
                    {"role": "assistant", "content": {"type": "text", "text": "Understood."}},
                ],
            }
        raise AssertionError(f"unexpected method {method}")


def test_list_returns_declared_specs():
    bridge = PromptBridge(FakeServer())
    specs = bridge.list_prompts()
    assert [s.name for s in specs] == ["code_review"]
    assert specs[0].argument_names() == ["language", "focus"]
    assert specs[0].arguments[0].required is True
    assert specs[0].arguments[1].required is False


def test_list_follows_pagination_cursor():
    server = FakeServer(pages=[[{"name": "a"}], [{"name": "b"}], [{"name": "c"}]])
    specs = PromptBridge(server).list_prompts()
    assert [s.name for s in specs] == ["a", "b", "c"]
    assert [p.get("cursor") for m, p in server.calls] == [None, "1", "2"]


def test_list_is_cached_until_refresh():
    server = FakeServer()
    bridge = PromptBridge(server)
    bridge.list_prompts()
    bridge.list_prompts()
    assert sum(1 for m, _ in server.calls if m == "prompts/list") == 1
    bridge.list_prompts(refresh=True)
    assert sum(1 for m, _ in server.calls if m == "prompts/list") == 2


def test_duplicate_prompt_name_is_rejected():
    server = FakeServer(prompts=[{"name": "x"}, {"name": "x"}])
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(server).list_prompts()
    assert e.value.code == ERR_PROTOCOL


def test_illegal_prompt_name_is_rejected():
    server = FakeServer(prompts=[{"name": "bad name with spaces"}])
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(server).list_prompts()
    assert e.value.code == ERR_PROTOCOL


def test_repeated_cursor_is_rejected():
    class Loop(FakeServer):
        def __call__(self, method, params):
            if method == "prompts/list":
                return {"prompts": [{"name": "a"}], "nextCursor": "same"}
            return super().__call__(method, params)

    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(Loop()).list_prompts()
    assert e.value.code == ERR_PROTOCOL


def test_missing_prompts_capability_is_refused_before_any_request():
    server = FakeServer()
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(server, server_capabilities={"tools": {}}).list_prompts()
    assert e.value.code == ERR_NO_CAPABILITY
    assert server.calls == []


def test_render_returns_chat_messages_with_real_argument():
    rendered = PromptBridge(FakeServer()).render("code_review", {"language": "rust"})
    assert rendered.as_chat() == [
        {"role": "user", "content": "Review this rust diff."},
        {"role": "assistant", "content": "Understood."},
    ]


def test_render_sends_arguments_to_prompts_get():
    server = FakeServer()
    PromptBridge(server).render("code_review", {"language": "go"})
    get_calls = [p for m, p in server.calls if m == "prompts/get"]
    assert get_calls == [{"name": "code_review", "arguments": {"language": "go"}}]


def test_render_missing_required_argument_fails_without_calling_get():
    server = FakeServer()
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(server).render("code_review", {"focus": "security"})
    assert e.value.code == ERR_MISSING_ARG
    assert not any(m == "prompts/get" for m, _ in server.calls)


def test_render_unknown_argument_is_rejected():
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(FakeServer()).render("code_review", {"language": "c", "bogus": "1"})
    assert e.value.code == ERR_BAD_ARG


def test_render_non_string_argument_is_rejected():
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(FakeServer()).render("code_review", {"language": 3})
    assert e.value.code == ERR_BAD_ARG


def test_render_unknown_prompt_name():
    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(FakeServer()).render("nope", {})
    assert e.value.code == ERR_UNKNOWN_PROMPT


def test_resource_block_becomes_text_or_marker():
    class Res(FakeServer):
        def __call__(self, method, params):
            if method == "prompts/get":
                return {"messages": [
                    {"role": "user", "content": {"type": "resource",
                                                 "resource": {"uri": "file:///a.txt", "text": "BODY"}}},
                    {"role": "user", "content": {"type": "resource",
                                                 "resource": {"uri": "mem://blob"}}},
                    {"role": "user", "content": {"type": "image", "data": "x", "mimeType": "image/png"}},
                ]}
            return super().__call__(method, params)

    msgs = PromptBridge(Res()).render("code_review", {"language": "py"}).messages
    assert [m.text for m in msgs] == ["BODY", "[resource: mem://blob]", "[image content omitted]"]


def test_bad_role_is_rejected():
    class Bad(FakeServer):
        def __call__(self, method, params):
            if method == "prompts/get":
                return {"messages": [{"role": "system", "content": {"type": "text", "text": "x"}}]}
            return super().__call__(method, params)

    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(Bad()).render("code_review", {"language": "py"})
    assert e.value.code == ERR_PROTOCOL


def test_zero_messages_is_rejected():
    class Empty(FakeServer):
        def __call__(self, method, params):
            if method == "prompts/get":
                return {"messages": []}
            return super().__call__(method, params)

    with pytest.raises(PromptBridgeError) as e:
        PromptBridge(Empty()).render("code_review", {"language": "py"})
    assert e.value.code == ERR_PROTOCOL


SERVER_SRC = textwrap.dedent('''
    import json, sys
    PROMPTS = [{"name": "greet", "description": "Greets",
                "arguments": [{"name": "who", "required": True}]}]
    for line in sys.stdin:
        msg = json.loads(line)
        if msg["method"] == "prompts/list":
            result = {"prompts": PROMPTS}
        elif msg["method"] == "prompts/get":
            who = msg["params"]["arguments"]["who"]
            result = {"messages": [{"role": "user",
                                    "content": {"type": "text", "text": "Hello, " + who}}]}
        else:
            result = {}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\\n")
        sys.stdout.flush()
''')


def test_end_to_end_against_real_stdio_server(tmp_path):
    script = tmp_path / "greet_server.py"
    script.write_text(SERVER_SRC, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, "-I", str(script)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    ids = iter(range(1, 1000))

    def request(method, params):
        msg = {"jsonrpc": "2.0", "id": next(ids), "method": method, "params": params}
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        reply = json.loads(proc.stdout.readline())
        return reply["result"]

    try:
        bridge = PromptBridge(request)
        assert [s.name for s in bridge.list_prompts()] == ["greet"]
        out = bridge.render("greet", {"who": "Kelly"})
        assert out.as_chat() == [{"role": "user", "content": "Hello, Kelly"}]
        with pytest.raises(PromptBridgeError) as e:
            bridge.render("greet", {})
        assert e.value.code == ERR_MISSING_ARG
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
    assert proc.returncode == 0


def test_main_pass_token_after_suite():
    """Run the suite in a child pytest, then print the pass token."""
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", __file__, "-k", "not main_pass_token"],
                         cwd=str(ROOT), capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
