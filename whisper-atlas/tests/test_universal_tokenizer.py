"""ATLAS-422: Unified tokenizer factory — real on-disk fixtures.

Used via Python312 (pytest + full stack):
    C:/Users/Kelly/AppData/Local/Programs/Python/Python312/python.exe -m pytest tests/test_universal_tokenizer.py -q
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from atlas.interfaces import TokenizerAdapter
from atlas.tokenizer.bpe import BYTE_TO_CHAR
from atlas.tokenizer.universal import (
    UniversalTokenizer,
    UniversalTokenizeError,
    load_tokenizer,
)

# ----------------------------------------------------------------------------
# Minimal real GGUF v3 writer (mirrors the builder in test_gguf_tokenizer_atlas048.py)
# ----------------------------------------------------------------------------
# GGUF metadata value type ids (raw wire values, not the gguf-py Enum ordinals).
U32, I32, F32, U64, F64, STR, ARR = 4, 5, 6, 10, 12, 8, 9


def _s(t: str) -> bytes:
    raw = t.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _scalar(vtype: int, val) -> bytes:
    return {U32: "<I", I32: "<i", F32: "<f", U64: "<Q", F64: "<d"}[vtype], struct.pack(
        {U32: "<I", I32: "<i", F32: "<f", U64: "<Q", F64: "<d"}[vtype], val)


def kv_str(key: str, val: str) -> bytes:
    return _s(key) + struct.pack("<I", STR) + _s(val)


def _pack(vtype: int, val) -> bytes:
    return struct.pack({U32: "<I", I32: "<i", F32: "<f", U64: "<Q", F64: "<d"}[vtype], val)


def kv_scalar(key: str, vtype: int, val) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + _pack(vtype, val)


def kv_str_array(key: str, items) -> bytes:
    body = b"".join(_s(i) for i in items)
    return _s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", STR, len(items)) + body


def kv_num_array(key: str, vtype: int, items) -> bytes:
    body = b"".join(_pack(vtype, i) for i in items)
    return _s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", vtype, len(items)) + body


def write_gguf(path: Path, kv_blocks: list[bytes], alignment: int = 32) -> Path:
    """Header + KVs + one F32[4] tensor with aligned data (parser-acceptable)."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv_blocks))
    head += b"".join(kv_blocks)
    head += _s("w") + struct.pack("<I", 1) + struct.pack("<Q", 4) \
        + struct.pack("<I", 0) + struct.pack("<Q", 0)
    pad = (-len(head)) % alignment
    path.write_bytes(head + b"\x00" * pad + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    return path


# ----------------------------------------------------------------------------
# Fixture builders
# ----------------------------------------------------------------------------
def _byte_vocab() -> dict[str, int]:
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for b in range(256):
        vocab[BYTE_TO_CHAR[b]] = 3 + b
    vocab["ab"] = 259
    vocab["abc"] = 260
    return vocab


def _write_hf_dir(path: Path) -> None:
    vocab = _byte_vocab()
    tj = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<unk>", "special": True},
            {"id": 1, "content": "<s>", "special": True},
            {"id": 2, "content": "</s>", "special": True},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": ["a b", "ab c"]},
    }
    (path / "tokenizer.json").write_text(json.dumps(tj), encoding="utf-8")
    (path / "model.safetensors").write_bytes(b"\x00" * 16)


def _write_spm_gguf(path: Path) -> Path:
    tokens = ["<unk>", "<s>", "</s>", "\u2581hello", "\u2581world",
              "<0xE2>", "<0x98>", "<0x80>"]
    scores = [0.0] * len(tokens)          # 0 so <unk> is never preferred
    ttypes = [1, 1, 1, 1, 1, 6, 6, 6]     # 1=NORMAL, 6=BYTE
    blocks = [
        kv_str("tokenizer.ggml.model", "llama"),
        kv_str_array("tokenizer.ggml.tokens", tokens),
        kv_num_array("tokenizer.ggml.scores", F32, scores),
        kv_num_array("tokenizer.ggml.token_type", I32, ttypes),
        kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
        kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
        kv_scalar("tokenizer.ggml.unknown_token_id", U32, 0),
    ]
    write_gguf(path, blocks)
    return path


def _write_bpe_gguf(path: Path) -> Path:
    # GgufBpe maps each UTF-8 byte to its <0xHH> token, so the vocab must
    # carry all 256 byte tokens plus any merged multi-byte pieces.
    tokens = [f"<0x{b:02X}>" for b in range(256)] + ["ab", "abc"]
    merges = ["<0x61> <0x62>", "ab <0x63>"]  # a+b->ab ; ab+c->abc
    blocks = [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str_array("tokenizer.ggml.tokens", tokens),
        kv_str_array("tokenizer.ggml.merges", merges),
        kv_scalar("tokenizer.ggml.bos_token_id", U32, 0),
        kv_scalar("tokenizer.ggml.eos_token_id", U32, 255),
    ]
    write_gguf(path, blocks)
    return path


# ----------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------
class TestHFPath:
    def test_autoselect_hf_dir_and_roundtrip(self, tmp_path):
        _write_hf_dir(tmp_path)
        tok = load_tokenizer(tmp_path)
        assert tok.kind == "hf_bpe"
        assert isinstance(tok, TokenizerAdapter)
        assert tok.eos_token_id() == 2
        assert tok.bos_token_id() == 1
        text = "hello world"
        assert tok.decode(tok.encode(text)) == text
        assert tok.stream_all(tok.encode(text)) == text

    def test_merges_are_applied(self, tmp_path):
        _write_hf_dir(tmp_path)
        tok = load_tokenizer(tmp_path)
        # "abc" should collapse via merges a+b->ab, ab+c->abc -> single id 260.
        assert tok.encode("abc") == [260]
        assert tok.decode([260]) == "abc"

    def test_streaming_emits_no_utf8_replacement_char(self, tmp_path):
        _write_hf_dir(tmp_path)
        tok = load_tokenizer(tmp_path)
        ids = tok.encode("hi 👋")
        assert "\ufffd" not in tok.stream_all(ids)
        assert tok.stream_all(ids) == tok.decode(ids) == "hi 👋"

    def test_negative_missing_tokenizer_json(self, tmp_path):
        (tmp_path / "model.safetensors").write_bytes(b"\x00" * 8)
        with pytest.raises(UniversalTokenizeError):
            load_tokenizer(tmp_path)


class TestGGUFPath:
    def test_autoselect_spm_and_streaming_utf8(self, tmp_path):
        gguf = _write_spm_gguf(tmp_path / "spm.gguf")
        tok = load_tokenizer(gguf)
        assert tok.kind == "gguf_spm"
        assert isinstance(tok, TokenizerAdapter)
        assert tok.eos_token_id() == 2
        assert tok.vocab_size == 8
        # Stream the emoji byte-fallback tokens E2 98 80 one at a time.
        bidx = [5, 6, 7]  # indices of <0xE2>, <0x98>, <0x80>
        assert tok.stream_all(bidx) == "☀"
        assert "\ufffd" not in tok.stream_all(bidx)
        assert tok.decode([3, 4]) == "hello world"
        # ▁hello=3, ▁world=4; the leading ▁ is SPM's dummy prefix space, which
        # decode() strips — strip it here too so stream and decode agree.
        assert tok.stream_all([3, 4]).lstrip() == "hello world"

    def test_autoselect_bpe_and_roundtrip(self, tmp_path):
        gguf = _write_bpe_gguf(tmp_path / "bpe.gguf")
        tok = load_tokenizer(gguf)
        assert tok.kind == "gguf_bpe"
        assert isinstance(tok, TokenizerAdapter)
        text = "hi 👋"
        assert tok.decode(tok.encode(text)) == text
        assert tok.stream_all(tok.encode(text)) == text
        assert tok.encode("abc") == [257]  # ab=256, abc=257
        assert tok.decode([257]) == "abc"

    def test_negative_gguf_without_embeded_tokenizer(self, tmp_path):
        # A GGUF with no tokenizer.ggml.tokens must be rejected.
        blocks = [kv_str("general.architecture", "llama")]
        write_gguf(tmp_path / "plain.gguf", blocks)
        with pytest.raises(UniversalTokenizeError):
            load_tokenizer(tmp_path / "plain.gguf")


class TestSelfTest:
    def test_self_test_runs(self, capfd):
        from atlas.tokenizer.universal import main, PASS_TOKEN
        assert main([]) == 0
        out = capfd.readouterr().out
        assert PASS_TOKEN in out
        assert PASS_TOKEN == "ATLAS_422_UNIVERSAL_TOKENIZER_OK"