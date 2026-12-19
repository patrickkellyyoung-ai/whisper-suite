"""Exact ATLAS IDs versus independently executed HuggingFace tokenizers.

Persistent synthetic GGUF vocabularies exercise three supported profiles;
this is not a pretrained model's vocabulary or chat-template certification.
"""
from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
from tokenizers import AddedToken, Tokenizer, decoders, models, normalizers, pre_tokenizers, processors, trainers

from atlas.silicon.gguf_tokenizer import GgufTokenizer
from atlas.silicon.kernels.embed_cu import EMBED_CUDA_SRC
from atlas.silicon.nvrtc_driver import get_driver
from test_silicon_087_tokenizer import _kv_array, _kv_scalar, _kv_str, _write_gguf, F32, I32, STR, U32

WORK = ROOT / "target" / "silicon_106_fixtures"
CORPUS = [
    "", "hello", "hello world", "aaaaa abab ababa", "def f(x):\n    return x + 1",
    '{"model":"atlas","n":32}', "  hello\tworld\n", "caf\u00e9 r\u00e9sum\u00e9",
    "\u65e5\u672c\u8a9e \U0001f680 \u03b1\u03b2", "hello<|bos|>world<|eos|>",
]


def _persist_pair(name, metadata, hf):
    WORK.mkdir(parents=True, exist_ok=True)
    gguf = _write_gguf(WORK / f"{name}.gguf", metadata)
    reference = WORK / f"{name}.tokenizer.json"
    hf.save(str(reference))
    return GgufTokenizer.from_gguf(gguf), Tokenizer.from_file(str(reference))


def _byte_alphabet():
    ordinary = [*range(33, 127), *range(161, 173), *range(174, 256)]
    mapping = {chr(byte): byte for byte in ordinary}
    for extra, byte in enumerate(byte for byte in range(256) if byte not in ordinary):
        mapping[chr(256 + extra)] = byte
    return mapping


def _bpe_pair():
    hf = Tokenizer(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    hf.decoder = decoders.ByteLevel()
    hf.train_from_iterator(CORPUS, trainers.BpeTrainer(
        vocab_size=400, min_frequency=1, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=["<|bos|>", "<|eos|>"]))
    model = json.loads(hf.to_str())["model"]
    alphabet = _byte_alphabet()

    def raw_piece(piece):
        if piece in ("<|bos|>", "<|eos|>"):
            return piece
        return "".join(f"<0x{alphabet[char]:02X}>" for char in piece)

    tokens = [raw_piece(piece) for piece, _ in sorted(model["vocab"].items(), key=lambda item: item[1])]
    merges = [" ".join(raw_piece(piece) for piece in pair) for pair in model["merges"]]
    return _persist_pair("raw_byte_bpe", [
        _kv_str("tokenizer.ggml.model", "gpt2"),
        _kv_array("tokenizer.ggml.tokens", STR, tokens),
        _kv_array("tokenizer.ggml.merges", STR, merges),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, hf.token_to_id("<|bos|>")),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, hf.token_to_id("<|eos|>")),
    ], hf)


def _wordpiece_pair():
    tokens = ["[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "##s", "cafe",
              "!", ",", "a", "b", "ab", "\u65e5", "\u672c", "\u8a9e"]
    hf = Tokenizer(models.WordPiece({token: index for index, token in enumerate(tokens)}, unk_token="[UNK]"))
    hf.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True)
    hf.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    hf.decoder = decoders.WordPiece()
    hf.add_special_tokens([AddedToken(token, special=True) for token in tokens[:4]])
    return _persist_pair("wordpiece", [
        _kv_str("tokenizer.ggml.model", "bert"),
        _kv_array("tokenizer.ggml.tokens", STR, tokens),
        _kv_array("tokenizer.ggml.token_type", I32, [2, 3, 3, 4] + [1] * (len(tokens) - 4)),
        _kv_scalar("tokenizer.ggml.unknown_token_id", U32, 0),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
    ], hf)


def _unigram_pair():
    space = "\u2581"
    text = "hello world cafe \u65e5\u672c\u8a9e \U0001f680"
    tokens = ["<unk>", "<s>", "</s>", space, space + "hello", space + "world",
              *sorted(set(text.replace(" ", "")))]
    scores = [0., 0., 0., -3., -1., -1.] + [-8.] * (len(tokens) - 6)
    hf = Tokenizer(models.Unigram(list(zip(tokens, scores)), unk_id=0))
    hf.normalizer = normalizers.Sequence([normalizers.Prepend(space), normalizers.Replace(" ", space)])
    hf.decoder = decoders.Metaspace(replacement=space, prepend_scheme="always")
    hf.add_special_tokens(["<s>", "</s>"])
    return _persist_pair("unigram", [
        _kv_str("tokenizer.ggml.model", "llama"),
        _kv_array("tokenizer.ggml.tokens", STR, tokens),
        _kv_array("tokenizer.ggml.scores", F32, scores),
        _kv_array("tokenizer.ggml.token_type", I32, [2, 3, 3] + [1] * (len(tokens) - 3)),
        _kv_scalar("tokenizer.ggml.unknown_token_id", U32, 0),
        _kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
        _kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
    ], hf)


def test_byte_bpe_exact_ids_utf8_merges_specials_and_roundtrip():
    native, hf = _bpe_pair()
    samples = CORPUS + ["unseen \U0001f9ea", "\x00\x01", "hellohello", "\u00e9" * 17]
    for text in samples:
        expected = hf.encode(text, add_special_tokens=False).ids
        assert native.encode(text) == expected, repr(text)
        assert native.decode(expected) == hf.decode(expected, skip_special_tokens=False) == text
    print(f"HF_RAW_BYTE_BPE_EXACT_ID_PARITY samples={len(samples)} vocab={native.vocab_size}")


def test_wordpiece_exact_ids_normalization_controls_unknowns_and_specials():
    native, hf = _wordpiece_pair()
    samples = ["", "Hello worlds, caf\u00e9!", "CAFE\u0301", "unknown", "a" * 101,
               "[CLS]Hello[MASK]world[SEP]", "\u65e5\u672c\u8a9e", "a\tb", "a\x00b",
               "a\u200bb", "a\ufffdb", "a\ue000b", "ab"]
    for text in samples:
        assert native.encode(text) == hf.encode(text, add_special_tokens=False).ids, repr(text)
    print(f"HF_WORDPIECE_EXACT_ID_PARITY samples={len(samples)} vocab={native.vocab_size}")


def test_unigram_exact_ids_scored_segmentation_spaces_and_bos_eos():
    native, hf = _unigram_pair()
    samples = ["", "hello", "hello world", "world hello", "hellohello", "  hello ",
               "cafe", "\u65e5\u672c\u8a9e \U0001f680"]
    for text in samples:
        expected = hf.encode(text, add_special_tokens=False).ids
        assert native.encode(text) == expected, repr(text)
        assert native.decode(expected, skip_special=True) == hf.decode(expected)
    hf.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)])
    for text in samples:
        assert native.encode(text, add_bos=True, add_eos=True) == hf.encode(text).ids
    print(f"HF_UNIGRAM_EXACT_ID_PARITY samples={len(samples)} vocab={native.vocab_size}")


@pytest.mark.parametrize("device", range(torch.cuda.device_count()))
def test_matching_token_ids_drive_real_native_cuda_embedding(device):
    native, hf = _bpe_pair()
    text = "hello \u65e5\u672c\u8a9e \U0001f680"
    ids = native.encode(text)
    expected_ids = hf.encode(text, add_special_tokens=False).ids
    assert ids == expected_ids and ids
    with torch.cuda.device(device):
        table = torch.arange(native.vocab_size * 17, dtype=torch.float32, device=f"cuda:{device}").reshape(-1, 17)
        token_ids = torch.tensor(ids, dtype=torch.int32, device=table.device)
        output = torch.empty((len(ids), 17), device=table.device)
        driver = get_driver()
        fn = driver.get_function(EMBED_CUDA_SRC, "embed_lookup_f32", device_idx=device)
        stream = torch.cuda.current_stream(device)
        driver.launch(fn, (len(ids), 1, 1), (32, 1, 1),
                      [table, token_ids, output, ctypes.c_int(17), ctypes.c_int(len(ids))],
                      stream_ptr=stream.cuda_stream)
        expected = torch.arange(native.vocab_size * 17, dtype=torch.float32).reshape(-1, 17)[expected_ids]
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("SILICON-106 native embedding acceptance requires live CUDA")
    result = pytest.main([__file__, "-q", "-s"])
    if result == 0:
        print("SILICON_106_OK")
    return result


if __name__ == "__main__":
    raise SystemExit(main())
