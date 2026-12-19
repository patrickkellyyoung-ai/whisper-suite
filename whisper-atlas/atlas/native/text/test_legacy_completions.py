"""Tests for the native /v1/completions legacy handler (ATLAS3-102)."""

import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
for p in (HERE, TEXT):
    if p not in sys.path:
        sys.path.insert(0, p)

import legacy_completions as lc  # noqa: E402
import spm_tokenizer as sp  # noqa: E402

S = sp.SPACE
CHARS = "abcdefghilmnoprstuwy"


def make_tokenizer():
    vocab = [(S, -2.0)] + [(c, -4.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(S + c, -3.0 - i * 0.01) for i, c in enumerate(CHARS)]
    vocab += [(sp.byte_piece(b), -30.0) for b in range(256)]
    return sp.UnigramTokenizer(vocab)


class FakeEngine:
    """Replies with a fixed string; records every generate call."""

    def __init__(self, reply="hello there"):
        self.tok = make_tokenizer()
        self.reply = reply
        self.calls = []

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def generate(self, prompt_ids, max_tokens, temperature, top_p, seed):
        self.calls.append({"prompt": list(prompt_ids), "max_tokens": max_tokens,
                           "temperature": temperature, "top_p": top_p, "seed": seed})
        full = self.encode(self.reply)
        if len(full) > max_tokens:
            return full[:max_tokens], "length"
        return full, "eos"


def ok(body, engine=None, now=lambda: 1700000000):
    status, payload = lc.handle_completions(body, engine or FakeEngine(), now=now)
    assert status == 200, payload
    return payload


def err(body, engine=None):
    status, payload = lc.handle_completions(body, engine or FakeEngine(), now=lambda: 0)
    assert status == 400
    return payload["error"]


# ---- response shape ------------------------------------------------------------------

def test_single_prompt_response_shape():
    out = ok({"prompt": "hi", "model": "m1"})
    assert out["object"] == "text_completion"
    assert out["id"].startswith("cmpl-")
    assert out["created"] == 1700000000
    assert out["model"] == "m1"
    choice = out["choices"][0]
    assert choice["index"] == 0 and choice["logprobs"] is None
    assert choice["finish_reason"] in ("stop", "length")


def test_default_model_name_when_absent():
    assert ok({"prompt": "hi"})["model"] == "atlas-native"


def test_usage_counts_prompt_and_completion_tokens():
    eng = FakeEngine("hello there")
    out = ok({"prompt": "hi"}, eng)
    u = out["usage"]
    assert u["prompt_tokens"] == len(eng.encode("hi"))
    assert u["completion_tokens"] == len(eng.encode("hello there"))
    assert u["total_tokens"] == u["prompt_tokens"] + u["completion_tokens"]


def test_text_is_decoded_from_generated_ids():
    out = ok({"prompt": "hi"}, FakeEngine("hello there"))
    assert out["choices"][0]["text"] == "hello there"


# ---- prompt forms ----------------------------------------------------------------------

def test_list_of_strings_gives_one_choice_each():
    out = ok({"prompt": ["hi", "there"]})
    assert [c["index"] for c in out["choices"]] == [0, 1]


def test_token_id_prompt_is_passed_through():
    eng = FakeEngine()
    ok({"prompt": [3, 4, 5]}, eng)
    assert eng.calls[0]["prompt"] == [3, 4, 5]


def test_list_of_token_lists_gives_one_choice_each():
    eng = FakeEngine()
    out = ok({"prompt": [[1, 2], [7]]}, eng)
    assert len(out["choices"]) == 2
    assert [c["prompt"] for c in eng.calls] == [[1, 2], [7]]


def test_missing_prompt_is_error_on_prompt_param():
    e = err({})
    assert e["param"] == "prompt" and e["type"] == "invalid_request_error"


def test_empty_prompt_list_rejected():
    assert err({"prompt": []})["param"] == "prompt"


def test_negative_token_id_rejected():
    assert "non-negative" in err({"prompt": [1, -2]})["message"]


def test_mixed_prompt_types_rejected():
    assert err({"prompt": ["a", 3]})["param"] == "prompt"


# ---- sampling options -------------------------------------------------------------------

def test_max_tokens_is_forwarded_and_enforced():
    eng = FakeEngine("hello there friend")
    out = ok({"prompt": "hi", "max_tokens": 2}, eng)
    assert eng.calls[0]["max_tokens"] == 2
    assert out["choices"][0]["finish_reason"] == "length"
    assert out["usage"]["completion_tokens"] == 2


def test_default_max_tokens_is_16():
    eng = FakeEngine()
    ok({"prompt": "hi"}, eng)
    assert eng.calls[0]["max_tokens"] == lc.DEFAULT_MAX_TOKENS == 16


def test_temperature_and_top_p_forwarded():
    eng = FakeEngine()
    ok({"prompt": "hi", "temperature": 0.7, "top_p": 0.9}, eng)
    assert eng.calls[0]["temperature"] == pytest.approx(0.7)
    assert eng.calls[0]["top_p"] == pytest.approx(0.9)


def test_n_runs_separate_seeded_samples():
    eng = FakeEngine()
    out = ok({"prompt": "hi", "n": 3, "seed": 10}, eng)
    assert len(out["choices"]) == 3
    assert [c["seed"] for c in eng.calls] == [10, 11, 12]


def test_temperature_out_of_range_rejected():
    assert err({"prompt": "hi", "temperature": 3.0})["param"] == "temperature"


def test_top_p_out_of_range_rejected():
    assert err({"prompt": "hi", "top_p": 1.5})["param"] == "top_p"


def test_max_tokens_bool_rejected():
    assert err({"prompt": "hi", "max_tokens": True})["param"] == "max_tokens"


def test_n_above_limit_rejected():
    assert err({"prompt": "hi", "n": 9})["param"] == "n"


# ---- stop sequences ----------------------------------------------------------------------

def test_truncate_at_earliest_stop():
    assert lc.truncate_at_stop("abcXdefYg", ["Y", "X"]) == ("abc", True)


def test_truncate_without_stop_is_identity():
    assert lc.truncate_at_stop("abc", ["Z"]) == ("abc", False)


def test_stop_in_response_sets_finish_reason_stop():
    out = ok({"prompt": "hi", "stop": "there"}, FakeEngine("hello there friend"))
    assert out["choices"][0]["text"] == "hello "
    assert out["choices"][0]["finish_reason"] == "stop"


def test_stop_list_accepted_up_to_four():
    out = ok({"prompt": "hi", "stop": ["a", "b", "c", "d"]})
    assert out["choices"][0]["text"] is not None


def test_more_than_four_stops_rejected():
    assert err({"prompt": "hi", "stop": list("abcde")})["param"] == "stop"


def test_empty_stop_string_rejected():
    assert err({"prompt": "hi", "stop": ""})["param"] == "stop"


# ---- echo --------------------------------------------------------------------------------

def test_echo_prepends_prompt_text():
    out = ok({"prompt": "hi", "echo": True}, FakeEngine("hello there"))
    assert out["choices"][0]["text"].startswith("hi")


# ---- refused and invalid options -------------------------------------------------------------

@pytest.mark.parametrize("key", ["suffix", "logprobs", "best_of"])
def test_unsupported_options_refused(key):
    e = err({"prompt": "hi", key: 1})
    assert e["param"] == key


def test_null_unsupported_options_are_fine():
    ok({"prompt": "hi", "suffix": None, "logprobs": None})


def test_non_object_body_rejected():
    status, payload = lc.handle_completions(["not", "obj"], FakeEngine())
    assert status == 400


def test_model_must_be_string():
    assert err({"prompt": "hi", "model": 5})["param"] == "model"


# ---- streaming ------------------------------------------------------------------------------

def _sse(body, engine):
    status, it = lc.handle_completions(body, engine, now=lambda: 1)
    assert status == 200
    return list(it)


def test_stream_yields_data_lines_then_done():
    lines = _sse({"prompt": "hi", "stream": True}, FakeEngine("hello there"))
    assert all(line.startswith("data: ") and line.endswith("\n\n") for line in lines)
    assert lines[-1] == "data: [DONE]\n\n"


def test_stream_text_concatenates_to_non_stream_text():
    eng = FakeEngine("hello there friend")
    lines = _sse({"prompt": "hi", "stream": True}, eng)
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    streamed = "".join(c["choices"][0]["text"] for c in chunks)
    full = ok({"prompt": "hi"}, eng)["choices"][0]["text"]
    assert streamed == full


def test_stream_final_chunk_has_finish_reason_and_usage():
    lines = _sse({"prompt": "hi", "stream": True}, FakeEngine("hello there"))
    last = json.loads(lines[-2][6:])
    assert last["choices"][0]["finish_reason"] in ("stop", "length")
    assert "usage" in last and last["usage"]["total_tokens"] > 0


def test_stream_chunks_share_one_id():
    lines = _sse({"prompt": "hi", "stream": True}, FakeEngine("hello there"))
    ids = {json.loads(line[6:])["id"] for line in lines[:-1]}
    assert len(ids) == 1


def test_stream_with_stop_truncates():
    lines = _sse({"prompt": "hi", "stream": True, "stop": "there"},
                 FakeEngine("hello there friend"))
    chunks = [json.loads(line[6:]) for line in lines[:-1]]
    streamed = "".join(c["choices"][0]["text"] for c in chunks)
    assert streamed == "hello "
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_stream_with_n_above_one_rejected():
    assert err({"prompt": "hi", "stream": True, "n": 2})["param"] == "n"


def test_stream_with_multiple_prompts_rejected():
    assert err({"prompt": ["a", "b"], "stream": True})["param"] == "prompt"


def test_stream_with_echo_rejected():
    assert err({"prompt": "hi", "stream": True, "echo": True})["param"] == "echo"


def test_stream_flag_must_be_boolean():
    assert err({"prompt": "hi", "stream": "yes"})["param"] == "stream"


# ---- error payload ----------------------------------------------------------------------------

def test_error_payload_has_openai_fields():
    e = err({})
    assert set(e) == {"message", "type", "param", "code"}
    assert e["code"] is None


def test_completion_error_carries_status():
    exc = lc.CompletionError("boom", "x", status=422)
    assert exc.status == 422 and exc.param == "x"


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-102-R2 PASS")
    raise SystemExit(code)
