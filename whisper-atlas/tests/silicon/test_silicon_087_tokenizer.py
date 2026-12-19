"""SILICON-087: real GGUF metadata tokenizer and CUDA ID parity checks."""
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.silicon.gguf_tokenizer import GgufTokenizer, GgufTokenizerError  # noqa: E402

PASS_TOKEN = "SILICON_087_GGUF_TOKENIZER_PASS"
WORK = ROOT / "target" / "silicon_087_fixtures"

U32, I32, F32, STR, ARRAY = 4, 5, 6, 8, 9


def _s(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv_str(key: str, value: str) -> bytes:
    return _s(key) + struct.pack("<I", STR) + _s(value)


def _kv_scalar(key: str, kind: int, value: int | float) -> bytes:
    fmt = {U32: "<I", I32: "<i", F32: "<f"}[kind]
    return _s(key) + struct.pack("<I", kind) + struct.pack(fmt, value)


def _kv_array(key: str, item_kind: int, values) -> bytes:
    fmt = {U32: "<I", I32: "<i", F32: "<f"}.get(item_kind)
    if item_kind == STR:
        payload = b"".join(_s(value) for value in values)
    else:
        payload = b"".join(struct.pack(fmt, value) for value in values)
    return _s(key) + struct.pack("<I", ARRAY) + struct.pack("<IQ", item_kind, len(values)) + payload


def _write_gguf(path: Path, metadata: list[bytes]) -> Path:
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, len(metadata)) + b"".join(metadata)
    # One small F32 tensor makes this a complete, valid GGUF v3 file while the
    # tokenizer loader reads only the metadata section.
    tensor = _s("fixture.weight") + struct.pack("<I", 1) + struct.pack("<Q", 4)
    tensor += struct.pack("<I", 0) + struct.pack("<Q", 0)
    header += tensor
    header += b"\x00" * ((-len(header)) % 32)
    path.write_bytes(header + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    return path


def _fixture_files() -> dict[str, Path]:
    WORK.mkdir(parents=True, exist_ok=True)
    bpe_tokens = ["<|bos|>", "<|eos|>", *[f"<0x{byte:02X}>" for byte in range(256)], "he", "hel", "hell", "hello"]
    bpe_merges = ["<0x68> <0x65>", "he <0x6C>", "hel <0x6C>", "hell <0x6F>"]
    bpe = _write_gguf(WORK / "tiny_bpe.gguf", [
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_array("tokenizer.ggml.tokens", STR, bpe_tokens),
        _kv_array("tokenizer.ggml.merges", STR, bpe_merges),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, 0),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, 1),
    ])
    spm_tokens = ["<unk>", "<s>", "</s>", "▁hi", "▁hello", "▁"]
    spm = _write_gguf(WORK / "tiny_spm.gguf", [
        _kv_str("tokenizer.ggml.model", "llama"),
        _kv_array("tokenizer.ggml.tokens", STR, spm_tokens),
        _kv_array("tokenizer.ggml.scores", F32, [0.0, 0.0, 0.0, -1.0, -2.0, -3.0]),
        _kv_array("tokenizer.ggml.token_type", I32, [2, 3, 3, 1, 1, 1]),
        _kv_scalar("tokenizer.ggml.unknown_token_id", U32, 0),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
    ])
    wp_tokens = ["[UNK]", "[CLS]", "[SEP]", "hello", "world", "##s", ",", "!", "cafe"]
    wordpiece = _write_gguf(WORK / "tiny_wordpiece.gguf", [
        _kv_str("tokenizer.ggml.model", "bert"),
        _kv_array("tokenizer.ggml.tokens", STR, wp_tokens),
        _kv_array("tokenizer.ggml.token_type", I32, [2, 3, 3, 1, 1, 1, 1, 1, 1]),
        _kv_scalar("tokenizer.ggml.unknown_token_id", U32, 0),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
    ])
    return {"bpe": bpe, "spm": spm, "wordpiece": wordpiece}


@pytest.fixture(scope="module")
def gguf_files():
    return _fixture_files()


def test_bpe_uses_embedded_merges_and_special_ids(gguf_files) -> None:
    tokenizer = GgufTokenizer.from_gguf(gguf_files["bpe"])
    assert tokenizer.kind == "bpe"
    assert tokenizer.vocab_size == 262
    assert tokenizer.decode(tokenizer.encode("hello")) == "hello"
    ids = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id and ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids) == "<|bos|>hello<|eos|>"


def test_sentencepiece_uses_scores_and_round_trips_embedded_vocab(gguf_files) -> None:
    tokenizer = GgufTokenizer.from_gguf(gguf_files["spm"])
    assert tokenizer.kind == "sentencepiece"
    ids = tokenizer.encode("hi hello")
    assert [tokenizer.tokens[token_id] for token_id in ids] == ["▁hi", "▁hello"]
    assert tokenizer.decode(ids) == "hi hello"


def test_wordpiece_longest_match_normalization_unknown_and_special_handling(gguf_files) -> None:
    tokenizer = GgufTokenizer.from_gguf(gguf_files["wordpiece"])
    assert tokenizer.kind == "wordpiece"
    ids = tokenizer.encode("Hello worlds, café!")
    assert [tokenizer.tokens[token_id] for token_id in ids] == ["hello", "world", "##s", ",", "cafe", "!"]
    assert tokenizer.decode(ids) == "hello worlds, cafe!"
    with_bos = tokenizer.encode("hello", add_bos=True, add_eos=True)
    assert tokenizer.decode(with_bos, skip_special=True) == "hello"
    embedded_specials = tokenizer.encode("[CLS]Hello[SEP]")
    assert embedded_specials == [1, 3, 2]
    assert tokenizer.decode(embedded_specials, skip_special=True) == "hello"
    assert tokenizer.encode("unsegmentable") == [0]


def test_encoded_token_ids_round_trip_through_live_cuda_when_available(gguf_files) -> None:
    import torch

    tokenizer = GgufTokenizer.from_gguf(gguf_files["wordpiece"])
    cpu_ids = tokenizer.encode("hello worlds")
    if torch.cuda.is_available():
        copied = torch.tensor(cpu_ids, dtype=torch.int64, device="cuda:0").cpu().tolist()
        assert copied == cpu_ids
        print(f"CUDA token-id parity verified on {torch.cuda.get_device_name(0)}")
    else:
        pytest.skip("CUDA unavailable; CPU GGUF tokenization tests still exercise the implementation")
    np.testing.assert_array_equal(np.asarray(cpu_ids, dtype=np.int64), copied)


def test_rejects_missing_vocab_and_out_of_range_special_ids() -> None:
    with pytest.raises(GgufTokenizerError, match="tokens is missing"):
        GgufTokenizer.from_metadata({"tokenizer.ggml.model": "bert"})
    with pytest.raises(GgufTokenizerError, match="outside vocabulary size"):
        GgufTokenizer.from_metadata({
            "tokenizer.ggml.model": "bert",
            "tokenizer.ggml.tokens": ["[UNK]"],
            "tokenizer.ggml.unknown_token_id": 0,
            "tokenizer.ggml.bos_token_id": 7,
        })


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
