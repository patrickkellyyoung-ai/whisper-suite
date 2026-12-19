"""End-to-end grammar + tool-calling suite (ATLAS3-114).

Combines three native pieces:

* ``tool_prompt_fmt``  (ATLAS3-089): renders tools and parses the tool call
* ``json_schema_gbnf`` (ATLAS3-092): compiles the tool's argument schema to GBNF
* ``grammar_mask``     (ATLAS3-093): constrains decoding to the grammar's language

The tool schema has a finite language (two cities x two units), so the set of
valid argument documents is enumerated exactly. Each test checks that the
GBNF grammar accepts exactly that set, that constrained decoding over random
logits always lands inside it, and that the emitted tool call parses back to
the same name and arguments.
"""

from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
import pytest

TEXT = r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (TEXT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import grammar_mask as gm  # noqa: E402
import json_schema_gbnf as jg  # noqa: E402
import tool_prompt_fmt as tf  # noqa: E402
from test_json_schema_gbnf import Grammar  # noqa: E402

CITIES = ["Paris", "Rome"]
UNITS = ["C", "F"]


def weather_tool():
    return {"type": "function", "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "enum": CITIES},
                "unit": {"type": "string", "enum": UNITS},
            },
            "required": ["city", "unit"],
        }}}


def time_tool():
    return {"type": "function", "function": {
        "name": "get_time",
        "parameters": {"type": "object",
                       "properties": {"tz": {"type": "string", "enum": ["UTC"]}},
                       "required": ["tz"]}}}


def language():
    """Every valid argument document, as the canonical json.dumps text."""
    docs = []
    for c, u in itertools.product(CITIES, UNITS):
        docs.append(json.dumps({"city": c, "unit": u}))
    return docs


@pytest.fixture(scope="module")
def args_grammar():
    return jg.compile_schema(weather_tool()["function"]["parameters"])


# ---- grammar matches the enumerated language ------------------------------------------

def test_grammar_accepts_every_valid_argument_document(args_grammar):
    g = Grammar(args_grammar)
    for doc in language():
        assert g.accepts(doc), doc


def test_grammar_rejects_values_outside_the_enum(args_grammar):
    g = Grammar(args_grammar)
    assert not g.accepts('{"city": "Tokyo", "unit": "C"}')
    assert not g.accepts('{"city": "Paris", "unit": "K"}')


def test_grammar_rejects_missing_required_argument(args_grammar):
    assert not Grammar(args_grammar).accepts('{"city": "Paris"}')


def test_grammar_accepts_whitespace_variants(args_grammar):
    assert Grammar(args_grammar).accepts('{ "city" : "Rome" ,  "unit" : "F" }')


# ---- constrained decoding stays inside the language ------------------------------------

def make_mask_decoder(docs, seed):
    """Character-level tokens. Prefix validity is the set of docs with that prefix."""
    vocab = sorted({ch for d in docs for ch in d} | {"<eos>"})
    eos = vocab.index("<eos>")
    rng = np.random.default_rng(seed)

    def accepts_prefix(s):
        return any(d.startswith(s) for d in docs)

    def is_complete(s):
        return s in docs

    def step(ids):
        return rng.standard_normal(len(vocab))

    return vocab, eos, accepts_prefix, is_complete, step


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_constrained_decode_yields_a_valid_document(seed):
    docs = language()
    vocab, eos, pre, comp, step = make_mask_decoder(docs, seed)
    ids, text = gm.constrained_greedy_decode(step, vocab, pre, comp, eos, 200)
    assert text in docs, text


def test_constrained_decode_is_deterministic_for_fixed_logits():
    docs = language()
    vocab, eos, pre, comp, _ = make_mask_decoder(docs, 0)
    fixed = np.random.default_rng(42).standard_normal(len(vocab))

    def step(ids):
        return fixed

    a = gm.constrained_greedy_decode(step, vocab, pre, comp, eos, 200)
    b = gm.constrained_greedy_decode(step, vocab, pre, comp, eos, 200)
    assert a == b


def test_constrained_output_is_accepted_by_gbnf(args_grammar):
    docs = language()
    vocab, eos, pre, comp, step = make_mask_decoder(docs, 7)
    _, text = gm.constrained_greedy_decode(step, vocab, pre, comp, eos, 200)
    assert Grammar(args_grammar).accepts(text)


# ---- tool-call round trip -----------------------------------------------------------------

@pytest.mark.parametrize("style", ["qwen", "hermes"])
def test_emitted_tool_call_parses_back_to_name_and_arguments(style):
    docs = language()
    vocab, eos, pre, comp, step = make_mask_decoder(docs, 11)
    _, args_text = gm.constrained_greedy_decode(step, vocab, pre, comp, eos, 200)
    args = json.loads(args_text)
    model_output = f'<tool_call>\n{json.dumps({"name": "get_weather", "arguments": args})}\n</tool_call>'
    calls = tf.parse_tool_calls(model_output, style)
    assert calls == [{"name": "get_weather", "arguments": args}]


def test_llama_style_call_round_trip():
    args = {"city": "Rome", "unit": "F"}
    out = json.dumps({"name": "get_weather", "parameters": args})
    assert tf.parse_tool_calls(out, "llama") == [{"name": "get_weather", "arguments": args}]


def test_invalid_arguments_fail_grammar_even_if_json_parses(args_grammar):
    bad = '<tool_call>{"name": "get_weather", "arguments": {"city": "Oslo", "unit": "C"}}</tool_call>'
    call = tf.parse_tool_calls(bad, "qwen")[0]
    assert not Grammar(args_grammar).accepts(json.dumps(call["arguments"]))


# ---- prompt and tool choice -------------------------------------------------------------------

def test_prompt_shows_the_enum_values():
    p = tf.format_prompt([{"role": "user", "content": "weather?"}], [weather_tool()],
                         style="qwen")
    for c in CITIES + UNITS:
        assert f'"{c}"' in p


def test_named_tool_choice_hides_other_tools_and_forces_a_call():
    p = tf.format_prompt([{"role": "user", "content": "x"}],
                         [weather_tool(), time_tool()],
                         tool_choice={"type": "function", "function": {"name": "get_time"}},
                         style="qwen")
    assert "get_time" in p and "get_weather" not in p
    assert "You must call one of the functions" in p


def test_tool_names_in_grammar_match_the_formatter_names():
    assert weather_tool()["function"]["name"] == "get_weather"
    assert tf.validate_tools([weather_tool()])[0]["function"]["name"] == "get_weather"


def test_grammar_for_time_tool_accepts_only_utc():
    g = Grammar(jg.compile_schema(time_tool()["function"]["parameters"]))
    assert g.accepts('{"tz": "UTC"}')
    assert not g.accepts('{"tz": "PST"}')


def test_language_is_exactly_the_four_documents(args_grammar):
    g = Grammar(args_grammar)
    accepted = []
    for c, u in itertools.product(CITIES + ["Oslo"], UNITS + ["K"]):
        doc = json.dumps({"city": c, "unit": u})
        if g.accepts(doc):
            accepted.append(doc)
    assert sorted(accepted) == sorted(language())


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-114-R2 PASS")
    raise SystemExit(code)
