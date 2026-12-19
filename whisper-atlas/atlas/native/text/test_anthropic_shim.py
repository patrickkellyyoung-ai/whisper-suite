"""Tests for the Anthropic /v1/messages compatibility shim (ATLAS3-104)."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
for p in (HERE, TEXT):
    if p not in sys.path:
        sys.path.insert(0, p)

import anthropic_shim as ash  # noqa: E402
import spm_tokenizer as sp  # noqa: E402
import tool_prompt_fmt as tf  # noqa: E402

S = sp.SPACE
CHARS = "abcdefghilmnoprstuwy"


def make_tokenizer():
    vocab = [(S, -2.0)] + [(c, -4.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(S + c, -3.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(sp.byte_piece(b), -30.0) for b in range(256)]
    return sp.UnigramTokenizer(vocab)


class FakeEngine:
    def __init__(self, reply="hello there friend"):
        self.tok = make_tokenizer()
        self.reply = reply
        self.calls = []

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def generate(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.calls.append({"prompt_ids": list(prompt_ids), "max_tokens": max_tokens,
                           "temperature": temperature, "top_p": top_p})
        full = self.encode(self.reply)
        if len(full) > max_tokens:
            return full[:max_tokens], "length"
        return full, "eos"


def body(**kw):
    base = {"model": "claude-native", "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}]}
    base.update(kw)
    return base


def call(b, eng=None, msg_id="msg_test"):
    return ash.handle_messages(b, eng or FakeEngine(), msg_id=msg_id)


def events(b, eng=None):
    status, it = call(b, eng)
    assert status == 200
    out = []
    for chunk in it:
        name = chunk.split("\n", 1)[0][len("event: "):]
        data = json.loads(chunk.split("data: ", 1)[1].strip())
        out.append((name, data))
    return out


# ---- non-streaming shape -----------------------------------------------------------------

def test_nonstream_message_shape():
    status, out = call(body())
    assert status == 200
    assert out["id"] == "msg_test"
    assert out["type"] == "message" and out["role"] == "assistant"
    assert out["model"] == "claude-native"
    assert out["content"] == [{"type": "text", "text": "hello there friend"}]


def test_end_turn_when_model_finishes():
    _, out = call(body())
    assert out["stop_reason"] == "end_turn"
    assert out["stop_sequence"] is None


def test_max_tokens_stop_reason_when_budget_runs_out():
    eng = FakeEngine("hello there friend")
    _, out = call(body(max_tokens=2), eng)
    assert out["stop_reason"] == "max_tokens"
    assert out["usage"]["output_tokens"] == 2


def test_usage_reports_input_and_output_tokens():
    eng = FakeEngine("hello there")
    _, out = call(body(), eng)
    assert out["usage"]["output_tokens"] == len(eng.encode("hello there"))
    assert out["usage"]["input_tokens"] > 0


def test_stop_sequence_truncates_and_reports():
    _, out = call(body(stop_sequences=["there"]))
    assert out["content"][0]["text"] == "hello "
    assert out["stop_reason"] == "stop_sequence"
    assert out["stop_sequence"] == "there"


def test_earliest_stop_sequence_wins():
    assert ash._truncate("abXcYd", ["Y", "X"]) == ("ab", "X")


def test_stop_sequences_limit_enforced():
    status, out = call(body(stop_sequences=list("abcde")))
    assert status == 400


# ---- request forms ------------------------------------------------------------------------

def test_content_as_block_list_is_flattened():
    eng = FakeEngine()
    call(body(messages=[{"role": "user", "content": [
        {"type": "text", "text": "he"}, {"type": "text", "text": "llo"}]}]), eng)
    rendered = tf.format_prompt([{"role": "user", "content": "hello"}], style="qwen")
    assert eng.calls[0]["prompt_ids"] == eng.encode(rendered)


def test_system_prompt_is_first_turn():
    eng = FakeEngine()
    call(body(system="be brief"), eng)
    rendered = tf.format_prompt([{"role": "system", "content": "be brief"},
                                 {"role": "user", "content": "hi"}], style="qwen")
    assert eng.calls[0]["prompt_ids"] == eng.encode(rendered)


def test_system_as_block_list_accepted():
    status, _ = call(body(system=[{"type": "text", "text": "be brief"}]))
    assert status == 200


def test_assistant_turn_in_history_is_kept():
    eng = FakeEngine()
    call(body(messages=[{"role": "user", "content": "a"},
                        {"role": "assistant", "content": "b"},
                        {"role": "user", "content": "c"}]), eng)
    assert len(eng.calls[0]["prompt_ids"]) == len(eng.encode(tf.format_prompt(
        [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
         {"role": "user", "content": "c"}], style="qwen")))


def test_sampling_parameters_forwarded():
    eng = FakeEngine()
    call(body(temperature=0.3, top_p=0.8), eng)
    assert eng.calls[0]["temperature"] == pytest.approx(0.3)
    assert eng.calls[0]["top_p"] == pytest.approx(0.8)


# ---- validation and refusals --------------------------------------------------------------

def assert_400(b):
    status, payload = call(b)
    assert status == 400
    assert payload["type"] == "error"
    assert payload["error"]["type"] == "invalid_request_error"
    return payload["error"]["message"]


def test_max_tokens_is_required():
    b = body()
    del b["max_tokens"]
    assert "max_tokens" in assert_400(b)


def test_max_tokens_bool_rejected():
    assert "max_tokens" in assert_400(body(max_tokens=True))


def test_model_is_required():
    b = body()
    del b["model"]
    assert "model" in assert_400(b)


def test_messages_required():
    assert "messages" in assert_400(body(messages=[]))


def test_role_must_be_user_or_assistant():
    assert "role" in assert_400(body(messages=[{"role": "system", "content": "x"}]))


def test_image_block_refused():
    msg = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "data": "AAAA"}}]}]
    assert "image" in assert_400(body(messages=msg))


def test_tool_use_block_refused():
    msg = [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x"}]}]
    assert "tool_use" in assert_400(body(messages=msg))


def test_tools_refused():
    assert "tools" in assert_400(body(tools=[{"name": "x"}]))


def test_empty_tools_list_is_fine():
    status, _ = call(body(tools=[]))
    assert status == 200


def test_top_k_refused():
    assert "top_k" in assert_400(body(top_k=5))


def test_temperature_range_enforced():
    assert "temperature" in assert_400(body(temperature=1.5))


def test_stream_must_be_boolean():
    assert "stream" in assert_400(body(stream="yes"))


def test_non_object_body_rejected():
    status, payload = ash.handle_messages(["x"], FakeEngine())
    assert status == 400


# ---- streaming events -----------------------------------------------------------------------

def test_stream_event_order():
    names = [n for n, _ in events(body(stream=True))]
    assert names[0] == "message_start"
    assert names[1] == "content_block_start"
    assert names[-3:] == ["content_block_stop", "message_delta", "message_stop"]
    assert all(n == "content_block_delta" for n in names[2:-3])


def test_stream_deltas_join_to_nonstream_text():
    eng = FakeEngine("hello there friend")
    ev = events(body(stream=True), eng)
    streamed = "".join(d["delta"]["text"] for n, d in ev if n == "content_block_delta")
    _, full = call(body(), eng)
    assert streamed == full["content"][0]["text"]


def test_message_start_has_empty_content_and_input_usage():
    ev = events(body(stream=True))
    start = ev[0][1]["message"]
    assert start["content"] == [] and start["usage"]["input_tokens"] > 0


def test_message_delta_carries_stop_reason_and_output_usage():
    ev = events(body(stream=True, stop_sequences=["there"]))
    delta = [d for n, d in ev if n == "message_delta"][0]
    assert delta["delta"]["stop_reason"] == "stop_sequence"
    assert delta["delta"]["stop_sequence"] == "there"
    assert delta["usage"]["output_tokens"] > 0


def test_stream_sse_format_is_event_then_data():
    _, it = call(body(stream=True))
    first = next(iter(it))
    assert first.startswith("event: message_start\ndata: ")
    assert first.endswith("\n\n")


def test_error_body_is_anthropic_shaped():
    payload = ash.error_body("boom")
    assert payload == {"type": "error",
                       "error": {"type": "invalid_request_error", "message": "boom"}}


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-104-R2 PASS")
    raise SystemExit(code)
