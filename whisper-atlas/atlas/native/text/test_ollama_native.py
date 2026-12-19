"""Tests for the native Ollama /api/generate and /api/chat adapter (ATLAS3-103)."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
for p in (HERE, TEXT):
    if p not in sys.path:
        sys.path.insert(0, p)

import ollama_native as on  # noqa: E402
import spm_tokenizer as sp  # noqa: E402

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
                           "temperature": temperature, "top_p": top_p, "seed": seed})
        full = self.encode(self.reply)
        if len(full) > max_tokens:
            return full[:max_tokens], "length"
        return full, "eos"


NOW = lambda: 1700000000.5  # noqa: E731


def gen(body, engine=None):
    return on.handle_generate(body, engine or FakeEngine(), now=NOW)


def chat(body, engine=None):
    return on.handle_chat(body, engine or FakeEngine(), now=NOW)


def nd(body, engine=None, fn=gen):
    status, it = fn(body, engine)
    assert status == 200
    return [json.loads(line) for line in it]


# ---- /api/generate, non-streaming ----------------------------------------------------

def test_generate_nonstream_shape():
    status, out = gen({"model": "m1", "prompt": "hi", "stream": False})
    assert status == 200
    assert out["model"] == "m1"
    assert out["done"] is True
    assert out["response"] == "hello there friend"
    assert out["created_at"].endswith("Z")


def test_generate_created_at_is_rfc3339_utc():
    _, out = gen({"model": "m1", "prompt": "hi", "stream": False})
    assert out["created_at"] == "2023-11-14T22:13:20.500000Z"


def test_generate_counts_tokens():
    eng = FakeEngine("hello there")
    _, out = gen({"model": "m", "prompt": "hi", "stream": False}, eng)
    assert out["prompt_eval_count"] == len(eng.encode("hi"))
    assert out["eval_count"] == len(eng.encode("hello there"))


def test_generate_num_predict_caps_and_sets_length_reason():
    eng = FakeEngine("hello there friend")
    _, out = gen({"model": "m", "prompt": "hi", "stream": False,
                  "options": {"num_predict": 2}}, eng)
    assert eng.calls[0]["max_tokens"] == 2
    assert out["done_reason"] == "length"


def test_default_num_predict_is_128():
    eng = FakeEngine()
    gen({"model": "m", "prompt": "hi", "stream": False}, eng)
    assert eng.calls[0]["max_tokens"] == on.DEFAULT_NUM_PREDICT == 128


def test_num_predict_minus_one_uses_server_cap():
    eng = FakeEngine()
    gen({"model": "m", "prompt": "hi", "stream": False, "options": {"num_predict": -1}}, eng)
    assert eng.calls[0]["max_tokens"] == on.SERVER_CAP


def test_options_map_to_sampling_arguments():
    eng = FakeEngine()
    gen({"model": "m", "prompt": "hi", "stream": False,
         "options": {"temperature": 0.2, "top_p": 0.5, "seed": 7}}, eng)
    c = eng.calls[0]
    assert c["temperature"] == pytest.approx(0.2)
    assert c["top_p"] == pytest.approx(0.5)
    assert c["seed"] == 7


def test_stop_option_truncates_and_sets_stop_reason():
    _, out = gen({"model": "m", "prompt": "hi", "stream": False,
                  "options": {"stop": "there"}})
    assert out["response"] == "hello "
    assert out["done_reason"] == "stop"


def test_system_is_prepended_to_prompt():
    eng = FakeEngine()
    gen({"model": "m", "prompt": "hi", "system": "be brief", "stream": False}, eng)
    assert eng.calls[0]["prompt_ids"] == eng.encode("be brief\nhi")


def test_model_is_required():
    status, out = gen({"prompt": "hi"})
    assert status == 400 and "model" in out["error"]


def test_prompt_must_be_string():
    status, out = gen({"model": "m", "prompt": 5})
    assert status == 400


def test_format_is_refused():
    status, out = gen({"model": "m", "prompt": "hi", "format": "json"})
    assert status == 400 and "format" in out["error"]


def test_bad_option_type_rejected():
    status, out = gen({"model": "m", "prompt": "hi", "options": {"temperature": "hot"}})
    assert status == 400 and "temperature" in out["error"]


def test_temperature_out_of_range_rejected():
    status, _ = gen({"model": "m", "prompt": "hi", "options": {"temperature": 9}})
    assert status == 400


def test_too_many_stop_sequences_rejected():
    status, _ = gen({"model": "m", "prompt": "hi",
                     "options": {"stop": ["a", "b", "c", "d", "e"]}})
    assert status == 400


def test_stream_flag_must_be_boolean():
    status, _ = gen({"model": "m", "prompt": "hi", "stream": "no"})
    assert status == 400


def test_raw_flag_is_accepted_without_effect():
    eng = FakeEngine()
    status, out = gen({"model": "m", "prompt": "hi", "raw": True, "stream": False}, eng)
    assert status == 200
    assert eng.calls[0]["prompt_ids"] == eng.encode("hi")


# ---- /api/generate, streaming ------------------------------------------------------------

def test_generate_stream_is_ndjson_ending_done():
    lines = nd({"model": "m", "prompt": "hi"})
    assert lines[-1]["done"] is True
    assert all(obj["done"] is False for obj in lines[:-1])


def test_generate_stream_pieces_join_to_full_response():
    eng = FakeEngine("hello there friend")
    lines = nd({"model": "m", "prompt": "hi"}, eng)
    streamed = "".join(obj["response"] for obj in lines)
    _, full = gen({"model": "m", "prompt": "hi", "stream": False}, eng)
    assert streamed == full["response"]


def test_generate_stream_final_line_carries_reason_and_counts():
    lines = nd({"model": "m", "prompt": "hi"}, FakeEngine("hello there"))
    last = lines[-1]
    assert last["done_reason"] in ("stop", "length")
    assert last["eval_count"] > 0 and last["prompt_eval_count"] > 0


def test_stream_is_default_when_stream_absent():
    status, it = gen({"model": "m", "prompt": "hi"})
    assert status == 200
    assert not isinstance(it, dict)


# ---- /api/chat -------------------------------------------------------------------------

MSGS = [{"role": "system", "content": "be brief"},
        {"role": "user", "content": "hi"}]


def test_chat_nonstream_returns_assistant_message():
    _, out = chat({"model": "m", "messages": MSGS, "stream": False})
    assert out["message"]["role"] == "assistant"
    assert out["message"]["content"] == "hello there friend"
    assert out["done"] is True


def test_chat_renders_messages_through_chatml():
    import tool_prompt_fmt as tf  # noqa: PLC0415

    eng = FakeEngine()
    chat({"model": "m", "messages": MSGS, "stream": False}, eng)
    rendered = tf.format_prompt(MSGS, style="qwen", add_generation_prompt=True)
    assert rendered.startswith("<|im_start|>system\nbe brief<|im_end|>")
    assert eng.calls[0]["prompt_ids"] == eng.encode(rendered)


def test_chat_counts_tokens():
    eng = FakeEngine("hello there")
    _, out = chat({"model": "m", "messages": MSGS, "stream": False}, eng)
    assert out["eval_count"] == len(eng.encode("hello there"))
    assert out["prompt_eval_count"] > 0


def test_chat_stream_chunks_use_message_content():
    lines = nd({"model": "m", "messages": MSGS}, FakeEngine("hello there"), fn=chat)
    assert all("message" in obj for obj in lines)
    streamed = "".join(obj["message"]["content"] for obj in lines)
    assert streamed == "hello there"
    assert lines[-1]["done"] is True


def test_chat_stream_pieces_match_nonstream():
    eng = FakeEngine("hello there friend")
    lines = nd({"model": "m", "messages": MSGS}, eng, fn=chat)
    _, full = chat({"model": "m", "messages": MSGS, "stream": False}, eng)
    assert "".join(obj["message"]["content"] for obj in lines) == full["message"]["content"]


def test_chat_requires_messages_list():
    status, out = chat({"model": "m", "messages": []})
    assert status == 400 and "messages" in out["error"]


def test_chat_rejects_unknown_role():
    status, out = chat({"model": "m", "messages": [{"role": "bot", "content": "x"}]})
    assert status == 400 and "role" in out["error"]


def test_chat_rejects_non_string_content():
    status, _ = chat({"model": "m", "messages": [{"role": "user", "content": 3}]})
    assert status == 400


def test_chat_format_refused():
    status, _ = chat({"model": "m", "messages": MSGS, "format": "json"})
    assert status == 400


def test_chat_model_required():
    status, out = chat({"messages": MSGS})
    assert status == 400


def test_non_object_body_rejected():
    assert gen(["x"])[0] == 400
    assert chat(["x"])[0] == 400


def test_error_payload_is_ollama_shape():
    _, out = gen({})
    assert set(out) == {"error"} and isinstance(out["error"], str)


def test_rfc3339_formatting_helper():
    assert on._rfc3339(0).startswith("1970-01-01T00:00:00")


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-103-R2 PASS")
    raise SystemExit(code)
