"""ATLAS-420 acceptance: GGUF SentencePiece/Unigram tokenizer round-trips.

pytest tests/test_gguf_spm.py — Viterbi segmentation chooses max-score
path; byte fallback round-trips arbitrary unicode exactly; GGUF header
tokenizer arrays load via from_gguf; real golden fixtures (no tokenizer
arrays) raise a clear error.
"""
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.tokenizer.gguf_spm import GGUFSPMTokenizer, SPMTokenizerError  # noqa: E402
from fixture_helpers import golden_path  # noqa: E402


def _vocab():
    tokens = ["<unk>", "<s>", "</s>",
              "▁the", "▁a", "the", "a", "t", "h", "e", " ", "▁",
              "hello", "▁hello", "world", "▁world", "ing", "s"]
    scores = [-20.0, -1.0, -1.0,
              -0.5, -0.6, -2.0, -2.0, -3.0, -3.0, -3.0, -5.0, -4.0,
              -1.0, -0.9, -1.2, -1.1, -2.5, -2.8]
    types = [2, 3, 3] + [1] * (len(tokens) - 3)
    # all 256 byte pieces for exact byte fallback
    for b in range(256):
        tokens.append(f"<0x{b:02X}>")
        scores.append(-10.0)
        types.append(6)
    # single chars for a-z (so plain-ascii corpora use byte fallback only
    # where beneficial; letters not above get byte tokens)
    for ch in "abcdefghijklmnopqrstuvwxyz":
        if ch not in tokens:
            tokens.append(ch)
            scores.append(-3.0)
            types.append(1)
    return tokens, scores, types


@pytest.fixture(scope="module")
def tok():
    tokens, scores, types = _vocab()
    return GGUFSPMTokenizer(tokens, scores, types, bos_id=1, eos_id=2,
                            byte_fallback=True, add_bos=False, add_eos=False)


def test_viterbi_picks_max_score_segmentation(tok):
    ids = tok.encode("the")
    # ▁the (-0.5) beats ▁t+h+e (-3-3-3) and ▁+the (-4-2)
    assert tok.tokens[ids[0]] == "▁the"
    ids2 = tok.encode("hello world")
    pieces = [tok.tokens[i] for i in ids2]
    assert "▁hello" in pieces and "▁world" in pieces


def test_round_trip_corpus_exact(tok):
    corpus = [
        "hello world",
        "the quick brown fox jumps over the lazy dog",
        "spaces  and\ttabs\ttwo  spaces",
        "ünïcödé café résumé naïve",
        "emoji \U0001F600\U0001F1FA\U0001F1F8 and CJK \u4f60\u597d\u4e16\u754c",
        "12345 numbers & symbols !@#$%^&*()",
        "a",
        "",
        " leading space and trailing space ",
        "symbols already-marker-like text",
    ]
    for text in corpus:
        assert tok.decode(tok.encode(text)) == text, repr(text)


def test_byte_fallback_for_unseen_unicode(tok):
    # Characters with no piece: every UTF-8 byte must come back via <0xXX>.
    text = "\u00e9\u20ac\U0001F600"  # é € 😀 — none are vocab pieces
    ids = tok.encode(text)
    byte_pieces = [tok.tokens[i] for i in ids if tok.token_types[i] == 6]
    assert byte_pieces, "expected byte-fallback pieces"
    assert tok.decode(ids) == text


def test_no_fallback_unknown_handling():
    tokens = ["<unk>", "▁a", "a"]
    scores = [-20.0, -1.0, -1.0]
    types = [2, 1, 1]
    t = GGUFSPMTokenizer(tokens, scores, types, unk_id=0, byte_fallback=False)
    ids = t.encode("aΩa")  # Ω uncovered -> unk
    assert ids[0] == t._id_of["▁a"]
    assert 0 in ids
    assert t.decode(ids) == "a\ufffda"


def _gguf_with_tokenizer(path: Path, tokens, scores, types):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b

    def kv_str(k, v):
        return s(k) + struct.pack("<I", 8) + s(v)

    def kv_arr(k, etype, items):
        out = s(k) + struct.pack("<I", 9) + struct.pack("<IQ", etype, len(items))
        for it in items:
            out += s(it) if etype == 8 else struct.pack({4: "<I", 6: "<f"}[etype], it)
        return out

    kvs = b"".join([
        kv_str("general.architecture", "llama"),
        kv_arr("tokenizer.ggml.tokens", 8, tokens),
        kv_arr("tokenizer.ggml.scores", 6, scores),
        kv_arr("tokenizer.ggml.token_type", 4, types),
        s("tokenizer.ggml.byte_fallback") + struct.pack("<I", 7) + b"\x01",
        s("tokenizer.ggml.bos_token_id") + struct.pack("<I", 4) + struct.pack("<I", 1),
        s("tokenizer.ggml.eos_token_id") + struct.pack("<I", 4) + struct.pack("<I", 2),
    ])
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 7) + kvs
    header += s("output.weight") + struct.pack("<I", 2) + struct.pack("<QQ", 3, 2) \
        + struct.pack("<IQ", 0, 0)
    path.write_bytes(header)
    return path


def test_from_gguf_header_arrays_round_trip(tmp_path):
    tokens, scores, types = _vocab()
    path = _gguf_with_tokenizer(tmp_path / "spm.gguf", tokens, scores, types)
    t = GGUFSPMTokenizer.from_gguf(path)
    assert t.byte_fallback is True and t.bos_id == 1 and t.eos_id == 2
    for text in ("hello world", "ünïcödé \U0001F600", "the a"):
        assert t.decode(t.encode(text)) == text, repr(text)


def test_golden_fixtures_without_tokenizer_arrays_error_clearly():
    # Golden tiny fixtures carry no tokenizer.ggml.* arrays.
    with pytest.raises(SPMTokenizerError, match="tokenizer.ggml.tokens"):
        GGUFSPMTokenizer.from_gguf(golden_path("model_f32.gguf"))


def test_specials_skipped_on_decode_by_default(tok):
    ids = [tok.bos_id] + tok.encode("hello") + [tok.eos_id]
    assert tok.decode(ids) == "hello"
    assert tok.decode(ids, include_specials=True) == "<s>hello</s>"


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v"])
    if rc == 0:
        print("PASS: Viterbi/Unigram SPM round-trips corpus with exact byte fallback (GGUF + synthetic)")
        print("ATLAS-420 PASS: GGUF SentencePiece/Unigram tokenizer")
    raise SystemExit(rc)
