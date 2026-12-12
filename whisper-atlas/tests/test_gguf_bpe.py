"""Round-trip tests for the GGUF BPE tokenizer (ATLAS-419)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from atlas.tokenizer.gguf_bpe import BpeError, GgufBpe


def _vocab() -> GgufBpe:
    tokens = [f"<0x{i:02X}>" for i in range(256)]
    tokens.extend([
        "he", "hel", "hell", "hello",
        "de", "def",
        "é",
        "<0xF0><0x9F>", "<0xF0><0x9F><0x98>", "😀",
        "<|eot_id|>", "<|begin_of_text|>",
    ])
    merges = [
        "<0x68> <0x65>",
        "he <0x6C>",
        "hel <0x6C>",
        "hell <0x6F>",
        "<0x64> <0x65>",
        "de <0x66>",
        "<0xC3> <0xA9>",
        "<0xF0> <0x9F>",
        "<0xF0><0x9F> <0x98>",
        "<0xF0><0x9F><0x98> <0x80>",
    ]
    return GgufBpe.from_metadata({
        "tokenizer.ggml.tokens": tokens,
        "tokenizer.ggml.merges": merges,
    })


def test_english_round_trip_and_merge():
    tok = _vocab()
    text = "hello hello"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert ids[0] == tok.id_of["hello"]
    assert tok.tokens[ids[2]] == "hello"


def test_code_round_trip():
    tok = _vocab()
    text = "def f():\n    return x + 1"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert ids[0] == tok.id_of["def"]


def test_unicode_round_trip():
    tok = _vocab()
    text = "café 😀 — naïve"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.id_of["é"] in ids
    assert tok.id_of["😀"] in ids


def test_special_tokens_stay_whole():
    tok = _vocab()
    text = "<|begin_of_text|>hello<|eot_id|>"
    ids = tok.encode(text)
    assert ids[0] == tok.id_of["<|begin_of_text|>"]
    assert ids[-1] == tok.id_of["<|eot_id|>"]
    assert tok.decode(ids) == text
    assert "<|eot_id|>" not in [tok.tokens[i] for i in ids[1:-1]]


def test_bad_merge_and_unknown_id():
    try:
        GgufBpe(["<0x61>"], merges=["alone"])
        raise AssertionError("a merge without two sides must fail")
    except BpeError as exc:
        assert "left right" in str(exc)
    tok = _vocab()
    try:
        tok.decode([9999])
        raise AssertionError("an unknown id must fail")
    except BpeError as exc:
        assert "9999" in str(exc)
