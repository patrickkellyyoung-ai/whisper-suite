"""Tokenizer 1-to-1 parity: native Unigram tokenizer vs HF `tokenizers` (ATLAS3-085).

The same vocabulary and scores are loaded into two implementations:

* the native ``UnigramTokenizer`` (atlas/native/text/spm_tokenizer.py)
* Hugging Face ``tokenizers`` ``models.Unigram``, with the same SentencePiece
  normalisation (space -> U+2581, leading U+2581)

Parity means identical token ids and pieces on every in-vocabulary input,
identical decodes, and identical total score. The vocabulary is generated
deterministically and has distinct scores, so the best segmentation is unique
and the comparison is exact.

Scope: this checks against HF tokenizers, not a GGUF file. The `gguf` package
is not installed here, so GGUF vocab loading is not covered by this suite.
"""

from __future__ import annotations

import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, r"C:\Users\Kelly\Desktop\Projects\whisper_atlas\atlas\native\text"):
    if p not in sys.path:
        sys.path.insert(0, p)

import spm_tokenizer as sp  # noqa: E402

tokenizers = pytest.importorskip("tokenizers")
from tokenizers import Tokenizer, decoders, models, normalizers  # noqa: E402

S = sp.SPACE
ALPHABET = "abcde"


def build_vocab(seed: int = 85, n_extra: int = 120):
    """Deterministic vocabulary: every char and word-marked char, plus random pieces."""
    rng = random.Random(seed)
    pieces = {}
    for ch in ALPHABET:
        pieces[ch] = -6.0 - rng.random()
        pieces[S + ch] = -4.0 - rng.random()
    pieces[S] = -3.5 - rng.random()
    while len(pieces) < n_extra:
        length = rng.randint(2, 4)
        body = "".join(rng.choice(ALPHABET) for _ in range(length))
        if rng.random() < 0.4:
            body = S + body
        if body not in pieces:
            pieces[body] = -1.0 - 5.0 * rng.random()
    return sorted(pieces.items())


def hf_tokenizer(vocab):
    unk = [p for p, _ in vocab].index(sp.UNK) if any(p == sp.UNK for p, _ in vocab) else None
    vocab_with_unk = list(vocab)
    if unk is None:
        vocab_with_unk.append((sp.UNK, -1e4))
        unk = len(vocab_with_unk) - 1
    tok = Tokenizer(models.Unigram(vocab_with_unk, unk_id=unk, byte_fallback=False))
    tok.normalizer = normalizers.Sequence([
        normalizers.Prepend(S),
        normalizers.Replace(" ", S),
    ])
    tok.decoder = decoders.Sequence([
        decoders.Replace(S, " "),
        decoders.Strip(" ", 1, 0),
    ])
    return tok


@pytest.fixture(scope="module")
def pair():
    vocab = build_vocab()
    native = sp.UnigramTokenizer(vocab)
    hf = hf_tokenizer(vocab)
    return native, hf, dict(vocab)


def random_inputs(n: int, seed: int):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        words = [
            "".join(rng.choice(ALPHABET) for _ in range(rng.randint(1, 7)))
            for _ in range(rng.randint(1, 4))
        ]
        out.append(" ".join(words))
    return out


# ---- id-level parity ----------------------------------------------------------------

def test_fixed_inputs_match_hf_ids(pair):
    native, hf, _ = pair
    for text in ["a", "ab", "abc", "ab cd", "eeee", "dcba edcba", "bb  aa"]:
        assert native.encode(text).ids == hf.encode(text).ids, text


def test_random_inputs_match_hf_ids(pair):
    native, hf, _ = pair
    for text in random_inputs(300, seed=1):
        assert native.encode(text).ids == hf.encode(text).ids, text


def test_pieces_match_hf_tokens(pair):
    native, hf, _ = pair
    for text in random_inputs(100, seed=2):
        assert native.encode(text).pieces == hf.encode(text).tokens, text


def test_leading_space_matches_hf(pair):
    native, hf, _ = pair
    for text in [" a", " ab cd", "a "]:
        assert native.encode(text).ids == hf.encode(text).ids, repr(text)


def test_empty_input_matches_hf(pair):
    native, hf, _ = pair
    assert native.encode("").ids == hf.encode("").ids == []


# ---- score parity -------------------------------------------------------------------------

def test_total_score_equals_hf_segmentation_score(pair):
    native, hf, scores = pair
    for text in random_inputs(120, seed=3):
        hf_ids = hf.encode(text).tokens
        hf_score = sum(scores[p] for p in hf_ids)
        assert native.encode(text).score == pytest.approx(hf_score, abs=1e-9), text


def test_native_score_is_maximal_among_hf_segmentations(pair):
    """HF's chosen segmentation must not beat ours on the summed score."""
    native, hf, scores = pair
    for text in random_inputs(60, seed=4):
        hf_score = sum(scores[p] for p in hf.encode(text).tokens)
        assert native.encode(text).score >= hf_score - 1e-9, text


# ---- decode parity -------------------------------------------------------------------------

def test_native_decode_recovers_input_text(pair):
    native, _, _ = pair
    for text in random_inputs(120, seed=5):
        assert native.decode(native.encode(text).ids) == text


def hf_text_from_tokens(tokens):
    """Reference detokenisation: join the pieces, map U+2581 to space, drop the leading space."""
    return "".join(tokens).replace(S, " ")[1:]


def test_round_trip_both_implementations(pair):
    native, hf, _ = pair
    for text in random_inputs(80, seed=6):
        assert native.decode(native.encode(text).ids) == text
        assert hf_text_from_tokens(hf.encode(text).tokens) == text


# ---- unknown handling -------------------------------------------------------------------------

def test_unknown_char_maps_to_unk_in_both(pair):
    native, hf, _ = pair
    text = "az"
    n_ids = native.encode(text).ids
    h_ids = hf.encode(text).ids
    assert native.unk_id in n_ids
    assert hf.token_to_id(sp.UNK) in h_ids


def test_unknown_char_is_single_unk_in_both(pair):
    native, hf, _ = pair
    assert native.encode("z").ids.count(native.unk_id) == 1
    assert hf.encode("z").ids.count(hf.token_to_id(sp.UNK)) == 1


# ---- sanity of the fixture itself --------------------------------------------------------------

def test_vocab_covers_every_alphabet_char():
    vocab = dict(build_vocab())
    for ch in ALPHABET:
        assert ch in vocab and (S + ch) in vocab


def test_vocab_has_no_duplicates():
    vocab = build_vocab()
    assert len({p for p, _ in vocab}) == len(vocab)


def test_build_vocab_is_deterministic():
    assert build_vocab(seed=9) == build_vocab(seed=9)


def test_native_rejects_unknown_id_on_decode(pair):
    native, _, _ = pair
    with pytest.raises(sp.TokenizerError):
        native.decode([len(native.pieces) + 5])


if __name__ == "__main__":
    code = pytest.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-085-R2 PASS")
    raise SystemExit(code)
