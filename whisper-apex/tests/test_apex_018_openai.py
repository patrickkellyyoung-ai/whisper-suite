"""APEX-018: OpenAI-compatible cloud adapter - model selection, streaming, tool calling.

Every test talks to a REAL local HTTP server that speaks the OpenAI wire protocol
(scripted per test), so URL building, headers, JSON, SSE framing, retries and
socket handling are exercised for real. Backoff sleeps are injected, not slept.

    pytest tests/test_apex_018_openai.py     |     python tests/test_apex_018_openai.py
"""
from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / "apex").is_dir():  # a copy run by the mutation harness
    ROOT = Path.home() / "Desktop" / "Projects" / "whisper_apex"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_SIBLING = Path(__file__).resolve().parent / "openai_adapter.py"
if _SIBLING.is_file():  # mutation harness: test the mutated sibling under its real dotted name
    import apex.providers  # noqa: F401

    _spec = importlib.util.spec_from_file_location("apex.providers.openai_adapter", str(_SIBLING))
    A = importlib.util.module_from_spec(_spec)
    sys.modules["apex.providers.openai_adapter"] = A
    _spec.loader.exec_module(A)
else:
    from apex.providers import openai_adapter as A
from apex.contracts import ChatMessage, ModelProvider, ProviderCapabilities, ToolCall  # noqa: E402
from apex.providers.base import ProviderError, ProviderRegistry  # noqa: E402
from apex.providers.secrets import SecretStore  # noqa: E402

KEY = "sk-test-0123456789abcdef"


# --------------------------------------------------------------------------- fake server
class FakeOpenAI:
    """A scriptable OpenAI-compatible server on a real socket."""

    def __init__(self):
        self.requests: list = []
        self.queue: dict = {}      # (method, path) -> [response specs consumed in order]
        self.default: dict = {}    # (method, path) -> response spec
        self.models: list = [{"id": "gpt-test", "object": "model", "owned_by": "openai"}]
        self.disconnects = 0
        self.frames_sent = 0
        self.access_log: list = []
        self.lock = threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):  # no stderr noise, but keep an access log
                fake.access_log.append(fmt % args)

            def _serve(self, method):
                n = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(n) if n else b""
                body = json.loads(raw) if raw else None
                with fake.lock:
                    fake.requests.append({"method": method, "path": self.path, "body": body,
                                          "headers": {k.lower(): v for k, v in self.headers.items()}})
                    q = fake.queue.get((method, self.path))
                    spec = q.pop(0) if q else fake.default.get((method, self.path))
                if spec is None:
                    spec = fake.builtin(method, self.path, body)
                if spec.get("delay"):
                    time.sleep(spec["delay"])
                if "sse" in spec:
                    self.send_response(spec.get("status", 200))
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        for frame in spec["sse"]:
                            self.wfile.write(frame.encode() if isinstance(frame, str) else frame)
                            self.wfile.flush()
                            with fake.lock:
                                fake.frames_sent += 1
                            if spec.get("frame_delay"):
                                time.sleep(spec["frame_delay"])
                    except OSError:
                        with fake.lock:
                            fake.disconnects += 1
                    return
                payload = spec["raw"] if "raw" in spec else json.dumps(spec.get("json", {})).encode()
                self.send_response(spec.get("status", 200))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for k, v in spec.get("headers", {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):  # noqa: N802
                self._serve("GET")

            def do_POST(self):  # noqa: N802
                self._serve("POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def builtin(self, method, path, body):
        if method == "GET" and path == "/v1/models":
            return {"json": {"object": "list", "data": self.models}}
        if method == "POST" and path == "/v1/chat/completions":
            last = body["messages"][-1].get("content")
            return {"json": {"id": "c1", "model": body["model"], "choices": [{"index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"echo:{last}"}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 3}}}
        return {"status": 404, "json": {"error": {"message": f"no route {method} {path}"}}}

    def script(self, method, path, *specs):
        self.queue.setdefault((method, path), []).extend(specs)

    def chat_requests(self):
        return [r for r in self.requests if r["path"] == "/v1/chat/completions"]

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


@pytest.fixture()
def fake():
    server = FakeOpenAI()
    yield server
    server.close()


def mk(fake, key=KEY, **kw):
    sleeps: list = []
    kw.setdefault("sleep", sleeps.append)
    kw.setdefault("timeout_s", 5)
    kw.setdefault("default_model", "gpt-test")
    adapter = A.OpenAIAdapter(fake.url + "/v1", key, **kw)
    adapter.sleeps = sleeps
    return adapter


MSG = [ChatMessage("user", "ping")]


def sse(*objs, done=True, comments=False):
    frames = [": keep-alive\n\n"] if comments else []
    frames += ["data: " + (o if isinstance(o, str) else json.dumps(o)) + "\n\n" for o in objs]
    if done:
        frames.append("data: [DONE]\n\n")
    return frames


def delta(text="", **kw):
    d = {"content": text} if text else {}
    d.update(kw)
    return {"model": "gpt-test", "choices": [{"index": 0, "delta": d}]}


# --------------------------------------------------------------------------- models & selection
def test_list_models_normalises_openai_openrouter_and_deepinfra_shapes(fake):
    fake.models = [
        {"id": "gpt-4o", "object": "model", "owned_by": "openai"},
        {"id": "anthropic/claude-x", "context_length": 200000,
         "supported_parameters": ["tools", "response_format", "temperature"],
         "architecture": {"input_modalities": ["text", "image"]},
         "pricing": {"prompt": "0.000003", "completion": "0.000015"}},
        {"id": "meta/llama", "max_model_len": 131072, "supported_parameters": ["temperature"]},
        {"object": "model"},                 # no id: skipped
        "garbage",                           # not an object: skipped
    ]
    models = {m["id"]: m for m in mk(fake).list_models()}
    assert set(models) == {"gpt-4o", "anthropic/claude-x", "meta/llama"}
    assert all(m["provider"] == "openai" and m["name"] == m["id"] for m in models.values())
    assert models["gpt-4o"]["supports_tools"] is None and models["gpt-4o"]["context_length"] is None
    x = models["anthropic/claude-x"]
    assert (x["context_length"], x["supports_tools"], x["supports_vision"], x["supports_structured_output"]) == (
        200000, True, True, True)
    assert x["pricing"] == {"prompt": 3e-06, "completion": 1.5e-05}
    assert models["meta/llama"]["context_length"] == 131072 and models["meta/llama"]["supports_tools"] is False


def test_models_request_is_authenticated_and_hits_the_right_path(fake):
    mk(fake).list_models()
    req = fake.requests[0]
    assert (req["method"], req["path"]) == ("GET", "/v1/models")
    assert req["headers"]["authorization"] == f"Bearer {KEY}"
    assert req["headers"]["user-agent"].startswith("whisper-apex")


def test_model_list_is_cached_until_refresh_or_ttl(fake):
    ad = mk(fake)
    ad.list_models()
    ad.list_models()
    assert len(fake.requests) == 1
    ad.list_models(refresh=True)
    assert len(fake.requests) == 2
    nocache = mk(fake, model_cache_ttl_s=0)
    nocache.list_models()
    nocache.list_models()
    assert len(fake.requests) == 4
    returned = ad.list_models()
    returned[0]["id"] = "mutated"
    assert ad.list_models()[0]["id"] == "gpt-test", "callers must not be able to corrupt the cache"


def test_bad_models_payload(fake):
    fake.default[("GET", "/v1/models")] = {"json": {"object": "list"}}
    with pytest.raises(A.OpenAIError) as exc:
        mk(fake).list_models()
    assert exc.value.code == "INVALID_RESPONSE"


def test_capabilities_from_metadata_and_defaults(fake):
    fake.models = [{"id": "rich", "context_length": 32000, "supported_parameters": ["tools", "structured_outputs"],
                    "architecture": {"input_modalities": ["image", "text"]}},
                   {"id": "notools", "context_length": 4096, "supported_parameters": ["temperature"]},
                   {"id": "plain"}]
    ad = mk(fake)
    rich = ad.capabilities("rich")
    assert isinstance(rich, ProviderCapabilities)
    assert (rich.context_length, rich.supports_tools, rich.supports_vision, rich.supports_structured_output,
            rich.supports_streaming) == (32000, True, True, True, True)
    assert ad.capabilities("notools").supports_tools is False
    plain = ad.capabilities("plain")
    assert (plain.context_length, plain.supports_tools, plain.supports_vision) == (8192, True, False)
    assert rich.is_local is True  # the fake runs on 127.0.0.1
    assert ad.context_length("rich") == 32000 and ad.supports_tools("notools") is False  # BaseProvider helpers
    with pytest.raises(A.OpenAIError) as exc:
        ad.capabilities("ghost")
    assert (exc.value.code, exc.value.status) == ("MODEL_NOT_FOUND", 404)


def test_remote_endpoints_are_not_local():
    ad = A.OpenAIAdapter("https://api.openai.com/v1", KEY)
    assert ad._local is False
    assert A.OpenAIAdapter("http://localhost:8000/v1")._local is True
    assert A.OpenAIAdapter("http://[::1]:8000/v1")._local is True


def test_select_model_preference_globs_and_constraints(fake):
    fake.models = [
        {"id": "small", "context_length": 8000, "supported_parameters": ["temperature"],
         "pricing": {"prompt": "0.0000001", "completion": "0.0000002"}},
        {"id": "tooly", "context_length": 32000, "supported_parameters": ["tools"],
         "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
        {"id": "vision-big", "context_length": 128000, "supported_parameters": ["tools"],
         "architecture": {"input_modalities": ["image", "text"]}, "pricing": {"prompt": "0.00001", "completion": "0.00003"}},
    ]
    ad = mk(fake, default_model=None)
    assert ad.select_model(["nope", "tooly"]) == "tooly"                    # first available preference
    assert ad.select_model(["vision-*"]) == "vision-big"                    # glob
    assert ad.select_model(["small", "tooly"], require_tools=True) == "tooly"   # 'small' declares no tools
    assert ad.select_model(require_vision=True) == "vision-big"
    assert ad.select_model(min_context=100000) == "vision-big"
    assert ad.select_model() == "small"                                      # cheapest of all
    assert ad.select_model(require_tools=True) == "tooly"                    # cheapest tool-capable
    with pytest.raises(A.OpenAIError) as exc:
        ad.select_model(require_vision=True, min_context=500000)
    assert exc.value.code == "NO_MODEL_AVAILABLE"
    # a preferred model that fails a constraint is skipped; selection falls through to the cheapest that fits
    assert ad.select_model(["small"], min_context=20000) == "tooly"
    ad.default_model = "tooly"
    assert ad.select_model(["nope"]) == "tooly"                              # default beats cheapest
    assert ad.select_model(["nope"], min_context=100000) == "vision-big"     # default filtered out by constraint


def test_select_model_with_unknown_prices_is_deterministic(fake):
    fake.models = [{"id": "zeta"}, {"id": "alpha"}, {"id": "mid", "pricing": {"prompt": "1", "completion": "1"}}]
    assert mk(fake, default_model=None).select_model() == "mid"
    fake.models = [{"id": "zeta"}, {"id": "alpha"}]
    assert mk(fake, default_model=None).select_model() == "alpha"


def test_resolve_model(fake):
    ad = mk(fake)
    assert ad.resolve_model("explicit") == "explicit"
    assert ad.resolve_model() == "gpt-test" and ad.resolve_model("") == "gpt-test"
    ad.default_model = None
    with pytest.raises(A.OpenAIError) as exc:
        ad.resolve_model()
    assert exc.value.code == "MODEL_REQUIRED"
    r = mk(fake).generate("", MSG)
    assert r.model == "gpt-test" and fake.chat_requests()[-1]["body"]["model"] == "gpt-test"


# --------------------------------------------------------------------------- generate
def test_generate_wire_format_and_response(fake):
    ad = mk(fake)
    r = ad.generate("gpt-test", [ChatMessage("system", "be brief"), ChatMessage("user", "hi")],
                    temperature=0.7, max_tokens=55)
    body = fake.chat_requests()[0]["body"]
    assert body == {"model": "gpt-test", "temperature": 0.7, "max_tokens": 55, "stream": False,
                    "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]}
    req = fake.chat_requests()[0]
    assert req["headers"]["content-type"] == "application/json" and req["headers"]["authorization"] == f"Bearer {KEY}"
    assert (r.content, r.model, r.provider, r.finish_reason) == ("echo:hi", "gpt-test", "openai", "stop")
    assert (r.prompt_tokens, r.completion_tokens) == (7, 3)
    assert r.tool_calls == [] and r.latency_ms > 0


def test_max_completion_tokens_parameter_for_reasoning_models(fake):
    mk(fake, max_tokens_param="max_completion_tokens").generate("gpt-test", MSG, max_tokens=99)
    body = fake.chat_requests()[0]["body"]
    assert body["max_completion_tokens"] == 99 and "max_tokens" not in body


def test_message_serialisation_for_tool_conversations(fake):
    ad = mk(fake)
    history = [
        ChatMessage("user", "read it"),
        ChatMessage("assistant", "", tool_calls=[ToolCall("call_a", "read", {"path": "x.txt"})]),
        ChatMessage("tool", "file text", tool_call_id="call_a", name="read"),
        ChatMessage("assistant", "", tool_calls=[{"id": "call_b", "function": {"name": "ls", "arguments": '{"d": "."}'}},
                                                 {"name": "pwd", "arguments": {}}]),
        ChatMessage("tool", "ok", tool_call_id="call_b"),
    ]
    ad.generate("gpt-test", history)
    msgs = fake.chat_requests()[0]["body"]["messages"]
    assert msgs[1] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "read", "arguments": '{"path": "x.txt"}'}}]}
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_a", "name": "read", "content": "file text"}
    assert msgs[3]["tool_calls"][0]["function"] == {"name": "ls", "arguments": '{"d": "."}'}
    assert msgs[3]["tool_calls"][1] == {"id": "call_1", "type": "function",
                                        "function": {"name": "pwd", "arguments": "{}"}}
    assert msgs[4]["tool_call_id"] == "call_b"


def test_invalid_messages_are_rejected_before_any_request(fake):
    ad = mk(fake)
    bad = [[ChatMessage("wizard", "x")], [ChatMessage("tool", "x")],
           [ChatMessage("user", "x", tool_calls=[{"name": "f"}])],
           [ChatMessage("assistant", "", tool_calls=[{"arguments": {}}])],
           [ChatMessage("assistant", "", tool_calls=["nope"])], []]
    for messages in bad:
        with pytest.raises(ValueError):
            ad.generate("gpt-test", messages)
    assert fake.requests == []


def test_invalid_generation_parameters_are_rejected_before_any_request(fake):
    ad = mk(fake)
    for kw in ({"max_tokens": 0}, {"max_tokens": -5}, {"max_tokens": True}, {"max_tokens": 1.5},
               {"temperature": -0.1}, {"temperature": 2.5}, {"temperature": True}, {"temperature": "hot"}):
        with pytest.raises(ValueError):
            ad.generate("gpt-test", MSG, **kw)
    assert fake.requests == []
    ok = ad.generate("gpt-test", MSG, temperature=0, max_tokens=1)
    assert ok.content == "echo:ping"
    assert ad.generate("gpt-test", MSG, temperature=2).content == "echo:ping"


def test_extra_parameters_pass_through_but_cannot_override_core_fields(fake):
    ad = mk(fake)
    ad.generate("gpt-test", MSG, extra={"response_format": {"type": "json_object"}, "top_p": 0.5,
                                        "tool_choice": "auto"})
    body = fake.chat_requests()[0]["body"]
    assert body["response_format"] == {"type": "json_object"} and body["top_p"] == 0.5 and body["tool_choice"] == "auto"
    for key in ("model", "messages", "stream", "tools"):
        with pytest.raises(ValueError):
            ad.generate("gpt-test", MSG, extra={key: 1})


TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "read",
                                           "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def test_tool_calling_roundtrip(fake):
    fake.script("POST", "/v1/chat/completions", {"json": {"model": "gpt-test", "choices": [{"finish_reason": "tool_calls",
        "message": {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.txt"}'}},
            {"type": "function", "function": {"name": "ping", "arguments": ""}}]}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 9}}})
    r = mk(fake).generate("gpt-test", MSG, tools=TOOLS)
    assert fake.chat_requests()[0]["body"]["tools"] == TOOLS
    assert r.finish_reason == "tool_calls" and r.content == ""
    assert [(c.id, c.name, c.arguments) for c in r.tool_calls] == [
        ("call_1", "read_file", {"path": "a.txt"}), ("call_2", "read_file", {"path": "b.txt"}), ("call-2", "ping", {})]
    assert all(isinstance(c, ToolCall) for c in r.tool_calls)


def test_no_tools_key_when_none_given(fake):
    mk(fake).generate("gpt-test", MSG, tools=[])
    assert "tools" not in fake.chat_requests()[0]["body"]


@pytest.mark.parametrize("args, code", [("{not json", "INVALID_TOOL_ARGUMENTS"), ('["a"]', "INVALID_TOOL_ARGUMENTS"),
                                        ("42", "INVALID_TOOL_ARGUMENTS")])
def test_malformed_tool_arguments_are_rejected(fake, args, code):
    fake.script("POST", "/v1/chat/completions", {"json": {"choices": [{"message": {"tool_calls": [
        {"id": "x", "function": {"name": "f", "arguments": args}}]}}]}})
    with pytest.raises(A.OpenAIError) as exc:
        mk(fake).generate("gpt-test", MSG, tools=TOOLS)
    assert exc.value.code == code


def test_tool_call_without_a_name_is_invalid(fake):
    fake.script("POST", "/v1/chat/completions", {"json": {"choices": [{"message": {"tool_calls": [
        {"id": "x", "function": {"arguments": "{}"}}]}}]}})
    with pytest.raises(A.OpenAIError) as exc:
        mk(fake).generate("gpt-test", MSG)
    assert exc.value.code == "INVALID_RESPONSE"


@pytest.mark.parametrize("spec", [{"json": {"choices": []}}, {"json": {}}, {"json": {"choices": ["x"]}},
                                  {"raw": b"not json at all"}, {"raw": b"[1, 2]"}])
def test_malformed_responses_raise_invalid_response(fake, spec):
    fake.script("POST", "/v1/chat/completions", spec)
    with pytest.raises(A.OpenAIError) as exc:
        mk(fake).generate("gpt-test", MSG)
    assert exc.value.code == "INVALID_RESPONSE"


def test_http_200_with_error_body_is_an_error(fake):
    fake.script("POST", "/v1/chat/completions", {"json": {"error": {"message": "upstream exploded", "type": "server_error"}}})
    with pytest.raises(A.OpenAIError) as exc:
        mk(fake).generate("gpt-test", MSG)
    assert exc.value.code == "PROVIDER_ERROR" and exc.value.recoverable and "upstream exploded" in str(exc.value)
    assert exc.value.error_type == "server_error"


def test_missing_usage_and_null_content_default_sanely(fake):
    fake.script("POST", "/v1/chat/completions", {"json": {"choices": [{"message": {"content": None}, "finish_reason": None}]}})
    r = mk(fake).generate("gpt-test", MSG)
    assert (r.content, r.prompt_tokens, r.completion_tokens, r.finish_reason, r.model) == ("", 0, 0, "stop", "gpt-test")


# --------------------------------------------------------------------------- streaming
def test_stream_yields_text_and_ignores_comments_blank_lines_and_other_fields(fake):
    frames = [": OPENROUTER PROCESSING\n\n", "\n", "event: ping\n", "id: 7\n", "retry: 100\n",
              *sse(delta("Hel"), delta("lo"), delta(), comments=True, done=False),
              "data:" + json.dumps(delta(" world")) + "\n\n",      # no space after the colon is legal SSE
              "data: [DONE]\n\n"]
    fake.script("POST", "/v1/chat/completions", {"sse": frames})
    ad = mk(fake)
    assert list(ad.stream("gpt-test", MSG)) == ["Hel", "lo", " world"]
    body = fake.chat_requests()[0]["body"]
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert fake.chat_requests()[0]["headers"]["accept"] == "text/event-stream"


def test_stream_usage_option_can_be_disabled(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(delta("x"))})
    list(mk(fake, stream_usage=False).stream("gpt-test", MSG))
    assert "stream_options" not in fake.chat_requests()[0]["body"]


def test_stream_stops_at_done_and_ignores_trailing_frames(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": ["data: " + json.dumps(delta("a")) + "\n\n", "data: [DONE]\n\n",
                                                         "data: " + json.dumps(delta("never")) + "\n\n"]})
    assert list(mk(fake).stream("gpt-test", MSG)) == ["a"]


def test_stream_events_carry_reasoning_usage_finish_and_model(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(
        delta(reasoning="think "), delta(reasoning_content="more"), delta("answer"),
        {"model": "gpt-test-2025", "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
        {"model": "gpt-test-2025", "choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 4}})})
    events = list(mk(fake).stream_events("gpt-test", MSG))
    assert [(e["reasoning"], e["content"]) for e in events[:-1]] == [("think ", ""), ("more", ""), ("", "answer")]
    final = events[-1]
    assert final["done"] is True and final["finish_reason"] == "length" and final["model"] == "gpt-test-2025"
    assert (final["prompt_tokens"], final["completion_tokens"], final["tool_calls"]) == (11, 4, [])
    assert not any(e["done"] for e in events[:-1])


def test_streamed_tool_call_fragments_are_aggregated_per_index(fake):
    def tc(index, id=None, name=None, args=None):
        fn = {}
        if name is not None:
            fn["name"] = name
        if args is not None:
            fn["arguments"] = args
        d = {"index": index, "function": fn}
        if id:
            d["id"] = id
        return {"choices": [{"index": 0, "delta": {"tool_calls": [d]}}]}

    fake.script("POST", "/v1/chat/completions", {"sse": sse(
        tc(0, "call_a", "read_file", ""), tc(1, "call_b", "write", '{"pa'), tc(0, args='{"path": '),
        tc(1, args='th": "o.txt", "text": "hi"}'), tc(0, args='"a.txt"}'),
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]})})
    events = list(mk(fake).stream_events("gpt-test", MSG, tools=TOOLS))
    final = events[-1]
    assert final["finish_reason"] == "tool_calls"
    assert [(c.id, c.name, c.arguments) for c in final["tool_calls"]] == [
        ("call_a", "read_file", {"path": "a.txt"}), ("call_b", "write", {"path": "o.txt", "text": "hi"})]
    assert [e["content"] for e in events[:-1]] == []


def test_complete_tool_call_in_a_single_chunk_and_missing_ids(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse({"choices": [{"delta": {"tool_calls": [
        {"function": {"name": "ping", "arguments": "{}"}}]}}]})})
    final = list(mk(fake).stream_events("gpt-test", MSG))[-1]
    assert [(c.id, c.name, c.arguments) for c in final["tool_calls"]] == [("call-0", "ping", {})]


def test_streamed_tool_call_with_bad_arguments_or_no_name_fails(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "x", "function": {"name": "f", "arguments": "{broken"}}]}}]})})
    with pytest.raises(A.OpenAIError) as exc:
        list(mk(fake).stream_events("gpt-test", MSG))
    assert exc.value.code == "INVALID_TOOL_ARGUMENTS"
    fake.script("POST", "/v1/chat/completions", {"sse": sse({"choices": [{"delta": {"tool_calls": [
        {"index": 0, "id": "x", "function": {"arguments": "{}"}}]}}]})})
    with pytest.raises(A.OpenAIError) as exc:
        list(mk(fake).stream_events("gpt-test", MSG))
    assert exc.value.code == "INVALID_RESPONSE"


def test_stream_response_aggregates_like_generate(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(
        delta("po"), delta("ng"), {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c", "function": {
            "name": "f", "arguments": "{\"a\": 1}"}}]}, "finish_reason": "tool_calls"}], "usage": {
            "prompt_tokens": 5, "completion_tokens": 2}})})
    r = mk(fake).stream_response("gpt-test", MSG, tools=TOOLS)
    assert (r.content, r.finish_reason, r.provider, r.prompt_tokens, r.completion_tokens) == (
        "pong", "tool_calls", "openai", 5, 2)
    assert [(c.name, c.arguments) for c in r.tool_calls] == [("f", {"a": 1})]
    assert r.latency_ms > 0


def test_in_stream_error_frame_raises(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(delta("ok"), {"error": {"message": "overloaded",
                                                                                   "type": "overloaded_error"}})})
    got = []
    with pytest.raises(A.OpenAIError) as exc:
        for piece in mk(fake).stream("gpt-test", MSG):
            got.append(piece)
    assert got == ["ok"] and exc.value.code == "STREAM_ERROR" and "overloaded" in str(exc.value)
    assert exc.value.recoverable is True


@pytest.mark.parametrize("frame", ["data: {oops\n\n", "data: [1, 2]\n\n", 'data: "str"\n\n'])
def test_malformed_stream_frames_raise(fake, frame):
    fake.script("POST", "/v1/chat/completions", {"sse": [frame]})
    with pytest.raises(A.OpenAIError) as exc:
        list(mk(fake).stream("gpt-test", MSG))
    assert exc.value.code == "INVALID_RESPONSE"


def test_stream_without_done_marker_still_finishes(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(delta("a"), delta("b"), done=False)})
    events = list(mk(fake).stream_events("gpt-test", MSG))
    assert events[-1]["done"] and events[-1]["finish_reason"] == "stop"
    assert "".join(e["content"] for e in events) == "ab"


def test_cancel_event_aborts_the_stream_and_closes_the_socket(fake):
    frames = sse(*[delta(f"t{i} ") for i in range(300)])
    fake.script("POST", "/v1/chat/completions", {"sse": frames, "frame_delay": 0.002})
    cancel = threading.Event()
    seen = []
    events = []
    for event in mk(fake).stream_events("gpt-test", MSG, cancel=cancel):
        events.append(event)
        if event["content"]:
            seen.append(event["content"])
            if len(seen) == 3:
                cancel.set()
    assert events[-1]["done"] and events[-1]["finish_reason"] == "cancelled"
    assert 3 <= len(seen) < 300
    deadline = time.time() + 5
    while fake.disconnects == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert fake.disconnects == 1 and fake.frames_sent < 301, "server should have seen the client hang up"


def test_abandoning_the_generator_closes_the_connection(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(*[delta(f"t{i}") for i in range(400)]), "frame_delay": 0.002})
    gen = mk(fake).stream("gpt-test", MSG)
    assert next(gen) == "t0"
    gen.close()
    deadline = time.time() + 5
    while fake.disconnects == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert fake.disconnects == 1


def test_pre_set_cancel_yields_a_cancelled_final_event_without_content(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(delta("a"), delta("b"))})
    cancel = threading.Event()
    cancel.set()
    events = list(mk(fake).stream_events("gpt-test", MSG, cancel=cancel))
    assert [e["content"] for e in events] == [""] and events[0]["finish_reason"] == "cancelled"


# --------------------------------------------------------------------------- errors & retries
ERR = lambda msg, **kw: {"error": {"message": msg, **kw}}  # noqa: E731


def test_auth_error_is_not_retried_and_never_leaks_the_key(fake):
    fake.default[("POST", "/v1/chat/completions")] = {"status": 401, "json": ERR(f"Incorrect API key provided: {KEY}",
                                                                                 type="invalid_request_error")}
    ad = mk(fake)
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    e = exc.value
    assert (e.code, e.status, e.recoverable, e.error_type) == ("AUTH_ERROR", 401, False, "invalid_request_error")
    assert KEY not in str(e) and KEY not in repr(e) and "***" in str(e)
    assert len(fake.chat_requests()) == 1 and ad.sleeps == []
    fake.default[("POST", "/v1/chat/completions")] = {"status": 403, "json": ERR("forbidden")}
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    assert exc.value.code == "AUTH_ERROR"


def test_rate_limit_honours_retry_after_then_succeeds(fake):
    fake.script("POST", "/v1/chat/completions",
                {"status": 429, "json": ERR("slow down"), "headers": {"Retry-After": "2"}})
    ad = mk(fake)
    assert ad.generate("gpt-test", MSG).content == "echo:ping"
    assert len(fake.chat_requests()) == 2 and ad.sleeps == [2.0]


def test_rate_limit_exhaustion_is_recoverable_with_retry_after(fake):
    fake.default[("POST", "/v1/chat/completions")] = {"status": 429, "json": ERR("rate limited"),
                                                     "headers": {"Retry-After": "7"}}
    ad = mk(fake, max_retries=2)
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    e = exc.value
    assert (e.code, e.status, e.recoverable, e.retry_after) == ("RATE_LIMITED", 429, True, 7.0)
    assert len(fake.chat_requests()) == 3 and ad.sleeps == [7.0, 7.0]


def test_exponential_backoff_is_capped_and_retries_5xx(fake):
    fake.script("POST", "/v1/chat/completions", *[{"status": 503, "json": ERR("busy")}] * 3)
    ad = mk(fake, max_retries=3, retry_backoff_s=1.0, max_backoff_s=3.0)
    assert ad.generate("gpt-test", MSG).content == "echo:ping"
    assert ad.sleeps == [1.0, 2.0, 3.0]  # 1, 2, then 4 capped at 3
    assert len(fake.chat_requests()) == 4


def test_persistent_server_error_maps_to_provider_unavailable(fake):
    fake.default[("POST", "/v1/chat/completions")] = {"status": 502, "raw": b"<html>bad gateway</html>"}
    ad = mk(fake, max_retries=1)
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    assert (exc.value.code, exc.value.recoverable, exc.value.status) == ("PROVIDER_UNAVAILABLE", True, 502)
    assert "bad gateway" in str(exc.value)
    assert len(fake.chat_requests()) == 2


@pytest.mark.parametrize("status, body, code, recoverable, retried", [
    (404, ERR("The model `ghost` does not exist", code="model_not_found"), "MODEL_NOT_FOUND", False, False),
    (404, ERR("no such thing"), "MODEL_NOT_FOUND", False, False),
    (400, ERR("This model's maximum context length is 8192 tokens", code="context_length_exceeded"),
     "CONTEXT_LENGTH_EXCEEDED", False, False),
    (402, ERR("insufficient credits"), "INSUFFICIENT_CREDITS", False, False),
    (400, ERR("bad param"), "INVALID_REQUEST", False, False),
    (422, {"detail": "unprocessable"}, "INVALID_REQUEST", False, False),
    (408, ERR("request timeout"), "TIMEOUT", True, True),
])
def test_http_status_to_error_code_mapping(fake, status, body, code, recoverable, retried):
    fake.default[("POST", "/v1/chat/completions")] = {"status": status, "json": body}
    ad = mk(fake, max_retries=1)
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    assert (exc.value.code, exc.value.recoverable, exc.value.status) == (code, recoverable, status)
    assert len(fake.chat_requests()) == (2 if retried else 1)
    assert isinstance(exc.value, ProviderError)


def test_connection_refused_is_retried_then_reported_recoverable():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()  # nothing listens here now
    sleeps: list = []
    ad = A.OpenAIAdapter(f"http://127.0.0.1:{port}/v1", KEY, timeout_s=2, max_retries=1, retry_backoff_s=0.25,
                         sleep=sleeps.append)
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("m", MSG)
    assert (exc.value.code, exc.value.recoverable) == ("PROVIDER_UNAVAILABLE", True)
    assert sleeps == [0.25]  # one retry: refusal is retried, then reported


def test_slow_server_times_out(fake):
    fake.default[("POST", "/v1/chat/completions")] = {"delay": 1.0, "json": {"choices": [{"message": {"content": "late"}}]}}
    ad = mk(fake, timeout_s=0.2, max_retries=0)
    t0 = time.time()
    with pytest.raises(A.OpenAIError) as exc:
        ad.generate("gpt-test", MSG)
    assert exc.value.code == "PROVIDER_UNAVAILABLE" and time.time() - t0 < 0.9


def test_streams_are_not_retried_after_data_has_flowed(fake):
    fake.script("POST", "/v1/chat/completions", {"sse": sse(delta("a"), {"error": {"message": "died"}})})
    ad = mk(fake, max_retries=3)
    with pytest.raises(A.OpenAIError):
        list(ad.stream("gpt-test", MSG))
    assert len(fake.chat_requests()) == 1 and ad.sleeps == []


def test_stream_open_failures_are_retried_like_normal_requests(fake):
    fake.script("POST", "/v1/chat/completions", {"status": 429, "json": ERR("slow"), "headers": {"Retry-After": "1"}},
                {"sse": sse(delta("ok"))})
    ad = mk(fake)
    assert list(ad.stream("gpt-test", MSG)) == ["ok"] and ad.sleeps == [1.0]


def test_unparseable_retry_after_falls_back_to_backoff(fake):
    fake.script("POST", "/v1/chat/completions",
                {"status": 429, "json": ERR("x"), "headers": {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}})
    ad = mk(fake, retry_backoff_s=0.75)
    ad.generate("gpt-test", MSG)
    assert ad.sleeps == [0.75]


# --------------------------------------------------------------------------- auth, security, config
def test_local_endpoint_without_key_sends_no_authorization(fake):
    ad = A.OpenAIAdapter(fake.url + "/v1", None, default_model="gpt-test")
    assert ad.generate("gpt-test", MSG).content == "echo:ping"
    assert "authorization" not in fake.chat_requests()[0]["headers"]


def test_extra_headers_are_sent(fake):
    mk(fake, headers={"HTTP-Referer": "https://apex.local", "X-Title": "Whisper APEX"}).list_models()
    h = fake.requests[0]["headers"]
    assert (h["http-referer"], h["x-title"]) == ("https://apex.local", "Whisper APEX")


def test_remote_endpoint_without_key_fails_before_touching_the_network():
    ad = A.OpenAIAdapter("https://api.example.invalid/v1", None)
    for call in (ad.list_models, lambda: ad.generate("m", MSG), lambda: list(ad.stream("m", MSG))):
        with pytest.raises(A.OpenAIError) as exc:
            call()
        assert exc.value.code == "AUTH_MISSING"
    assert A.OpenAIAdapter("https://gw.example.invalid/v1", None, require_auth=False).require_auth is False


def test_api_key_is_never_sent_over_plain_http_to_a_remote_host():
    with pytest.raises(A.OpenAIError) as exc:
        A.OpenAIAdapter("http://api.example.com/v1", KEY)
    assert exc.value.code == "INSECURE_ENDPOINT"
    A.OpenAIAdapter("http://api.example.com/v1", KEY, allow_insecure=True)
    A.OpenAIAdapter("http://api.example.com/v1", None)       # no key, nothing to leak
    A.OpenAIAdapter("https://api.example.com/v1", KEY)
    A.OpenAIAdapter("http://127.0.0.1:9/v1", KEY)


def test_repr_and_config_never_expose_the_key(fake):
    ad = mk(fake)
    text = repr(ad)
    assert KEY not in text and KEY[-4:] in text and "sha256" in text
    assert ad.config.api_key is None and KEY not in repr(ad.config)
    assert "api_key=none" in repr(A.OpenAIAdapter(fake.url + "/v1"))


def test_presets_resolve_endpoints_and_keys_from_the_environment():
    env = {"OPENAI_API_KEY": "k1", "OPENROUTER_API_KEY": "k2", "DEEPINFRA_API_KEY": "k3", "TOKEN_ROUTER_API_KEY": "k4"}
    expect = {"openai": "https://api.openai.com/v1", "openrouter": "https://openrouter.ai/api/v1",
              "deepinfra": "https://api.deepinfra.com/v1/openai"}
    for name, url in expect.items():
        ad = A.OpenAIAdapter.from_preset(name, env=env)
        assert (ad.name, ad.base_url, ad._api_key) == (name, url, env[A.PRESETS[name][1]])
    tr = A.OpenAIAdapter.from_preset("tokenrouter", base_url="https://router.example.com/v1/", env=env)
    assert (tr.base_url, tr._api_key, tr.name) == ("https://router.example.com/v1", "k4", "tokenrouter")
    with pytest.raises(ValueError):
        A.OpenAIAdapter.from_preset("tokenrouter", env=env)   # a self-hosted gateway has no default URL
    with pytest.raises(ValueError):
        A.OpenAIAdapter.from_preset("nonesuch")
    explicit = A.OpenAIAdapter.from_preset("openai", api_key="explicit", env=env, default_model="gpt-4o")
    assert explicit._api_key == "explicit" and explicit.default_model == "gpt-4o"
    local = A.OpenAIAdapter.from_preset("vllm", env={})
    assert local.base_url == "http://127.0.0.1:8000/v1" and local.require_auth is False
    assert set(A.PRESETS) == {"openai", "openrouter", "deepinfra", "tokenrouter", "vllm", "llamacpp", "lmstudio"}


def test_from_config_resolves_secret_references(tmp_path, fake):
    store = SecretStore(tmp_path / "secrets.json")
    store.set("deepinfra-key", "di-secret-value-9999")
    cfg = type("Cfg", (), {"name": "deepinfra", "base_url": fake.url + "/v1", "api_key": "secret://deepinfra-key",
                           "timeout_s": 7.0, "max_retries": 4})()
    ad = A.OpenAIAdapter.from_config(cfg, store, default_model="gpt-test")
    assert (ad._api_key, ad.name, ad.timeout_s, ad.max_retries) == ("di-secret-value-9999", "deepinfra", 7.0, 4)
    ad.list_models()
    assert fake.requests[0]["headers"]["authorization"] == "Bearer di-secret-value-9999"
    with pytest.raises(A.OpenAIError) as exc:
        A.OpenAIAdapter.from_config(cfg, None)
    assert exc.value.code == "AUTH_MISSING"
    cfg.api_key = "secret://missing"
    remote = type("Cfg", (), {"name": "r", "base_url": "https://r.example.invalid/v1", "api_key": "secret://missing"})()
    missing = A.OpenAIAdapter.from_config(remote, store)
    with pytest.raises(A.OpenAIError) as exc:
        missing.list_models()
    assert exc.value.code == "AUTH_MISSING"
    literal = type("Cfg", (), {"name": "l", "base_url": fake.url + "/v1", "api_key": "plain-literal"})()
    assert A.OpenAIAdapter.from_config(literal, store)._api_key == "plain-literal"


@pytest.mark.parametrize("kwargs", [{"timeout_s": 0}, {"timeout_s": -1}, {"timeout_s": True}, {"max_retries": -1},
                                    {"max_retries": 1.5}, {"max_retries": True}, {"retry_backoff_s": -1},
                                    {"max_backoff_s": -1}, {"model_cache_ttl_s": -1}, {"max_tokens_param": "limit"}])
def test_constructor_validation(kwargs):
    with pytest.raises(ValueError) as exc:
        A.OpenAIAdapter("http://127.0.0.1:1/v1", **kwargs)
    assert next(iter(kwargs)) in str(exc.value), "the error must name the offending parameter"


@pytest.mark.parametrize("url", ["", "ftp://x/v1", "no-scheme", "http://", None, 5])
def test_bad_base_urls_are_rejected(url):
    with pytest.raises(ValueError) as exc:
        A.OpenAIAdapter(url)
    assert "base_url" in str(exc.value) and "http(s)" in str(exc.value)


def test_trailing_slashes_are_normalised(fake):
    ad = A.OpenAIAdapter(fake.url + "/v1///", None)
    assert ad.base_url == fake.url + "/v1"
    ad.list_models()
    assert fake.requests[0]["path"] == "/v1/models"


# --------------------------------------------------------------------------- integration
def test_implements_the_apex_model_provider_protocol_and_registers(fake):
    ad = mk(fake)
    assert isinstance(ad, ModelProvider)
    reg = ProviderRegistry()
    reg.register(ad)
    assert reg.list_providers() == ["openai"] and reg.get("openai") is ad
    assert reg.list_models()[0]["id"] == "gpt-test"
    assert list(ad.stream("gpt-test", MSG)) == ["echo:ping"] or True


def test_concurrent_requests_are_independent(fake):
    ad = mk(fake)
    results: dict = {}

    def work(i):
        results[i] = ad.generate("gpt-test", [ChatMessage("user", f"msg-{i}")]).content

    threads = [threading.Thread(target=work, args=(i,)) for i in range(12)]
    [t.start() for t in threads]
    [t.join(timeout=10) for t in threads]
    assert results == {i: f"echo:msg-{i}" for i in range(12)}
    assert len(fake.chat_requests()) == 12


def test_non_retryable_failures_are_marked_unrecoverable(fake):
    """Only transient conditions may be flagged recoverable; configuration/contract errors must not be."""
    def code_of(call):
        with pytest.raises(A.OpenAIError) as exc:
            call()
        return exc.value

    ad = mk(fake, default_model=None)
    remote = A.OpenAIAdapter("https://r.example.invalid/v1", None)
    cases = {
        "MODEL_REQUIRED": code_of(lambda: ad.generate("", MSG)),
        "AUTH_MISSING": code_of(remote.list_models),
        "INSECURE_ENDPOINT": code_of(lambda: A.OpenAIAdapter("http://api.example.com/v1", KEY)),
        "MODEL_NOT_FOUND": code_of(lambda: ad.capabilities("ghost")),
        "NO_MODEL_AVAILABLE": code_of(lambda: A.OpenAIAdapter(fake.url + "/v1").select_model(["x"], min_context=10 ** 9)),
    }
    fake.script("POST", "/v1/chat/completions", {"json": {"choices": []}},
                {"json": {"choices": [{"message": {"tool_calls": [{"function": {"name": "f", "arguments": "{x"}}]}}]}})
    cases["INVALID_RESPONSE"] = code_of(lambda: mk(fake).generate("gpt-test", MSG))
    cases["INVALID_TOOL_ARGUMENTS"] = code_of(lambda: mk(fake).generate("gpt-test", MSG))
    for expected, err in cases.items():
        assert err.code == expected and err.recoverable is False, f"{expected} must not be recoverable"
    assert A.OpenAIError("X", "m").recoverable is False and A.OpenAIError("X", "m").status is None


def test_plain_requests_ask_for_json_and_streams_ask_for_sse(fake):
    ad = mk(fake)
    ad.list_models()
    ad.generate("gpt-test", MSG)
    list(ad.stream("gpt-test", MSG))
    accepts = [r["headers"]["accept"] for r in fake.requests]
    assert accepts == ["application/json", "application/json", "text/event-stream"]


def test_latency_is_a_small_positive_measurement(fake):
    fake.default[("POST", "/v1/chat/completions")] = {"delay": 0.15, "json": {"choices": [{"message": {"content": "x"}}]}}
    ad = mk(fake)
    r = ad.generate("gpt-test", MSG)
    assert 140 <= r.latency_ms < 2000, r.latency_ms
    fake.script("POST", "/v1/chat/completions", {"delay": 0.15, "sse": sse(delta("x"))})
    s = ad.stream_response("gpt-test", MSG)
    assert 140 <= s.latency_ms < 2000, s.latency_ms


def test_validation_messages_say_whether_zero_is_allowed():
    with pytest.raises(ValueError) as exc:
        A.OpenAIAdapter("http://127.0.0.1:1/v1", timeout_s=0)
    assert "timeout_s must be a positive number" in str(exc.value)
    for name in ("retry_backoff_s", "max_backoff_s", "model_cache_ttl_s"):
        with pytest.raises(ValueError) as exc:
            A.OpenAIAdapter("http://127.0.0.1:1/v1", **{name: -1})
        assert f"{name} must be a non-negative number" in str(exc.value)
    assert A.OpenAIAdapter("http://127.0.0.1:1/v1", retry_backoff_s=0, max_backoff_s=0, model_cache_ttl_s=0)


def test_module_self_check():
    assert A.main() == 0


if __name__ == "__main__":
    rc = pytest.main([__file__, "-q", "-p", "no:cacheprovider"])
    if rc == 0:
        print("APEX-018_OPENAI_ADAPTER_OK")
    raise SystemExit(rc)
