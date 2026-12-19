"""Tests for the native SentencePiece Unigram tokenizer (ATLAS3-082)."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import spm_tokenizer as sp  # noqa: E402

S = sp.SPACE


def base_vocab():
    return [
        (S, -2.0), ("a", -3.0), ("b", -3.0), ("c", -3.0),
        (S + "a", -1.0), ("ab", -2.5), ("abc", -4.0), (S + "ab", -1.5),
        ("bc", -2.0), ("d", -5.0),
    ]


def byte_vocab():
    return base_vocab() + [(sp.byte_piece(b), -20.0) for b in range(256)]


# ---- normalisation -----------------------------------------------------------------

def test_normalize_adds_leading_meta_and_replaces_spaces():
    assert sp.UnigramTokenizer.normalize("a b") == S + "a" + S + "b"


def test_normalize_empty_string_is_empty():
    assert sp.UnigramTokenizer.normalize("") == ""


def test_normalize_keeps_double_spaces_as_two_marks():
    assert sp.UnigramTokenizer.normalize("a  b") == S + "a" + S + S + "b"


# ---- construction -------------------------------------------------------------------

def test_empty_vocabulary_rejected():
    with pytest.raises(sp.TokenizerError, match="empty"):
        sp.UnigramTokenizer([])


def test_duplicate_piece_rejected():
    with pytest.raises(sp.TokenizerError, match="duplicate"):
        sp.UnigramTokenizer([("a", -1.0), ("a", -2.0)])


def test_non_finite_score_rejected():
    with pytest.raises(sp.TokenizerError, match="non-finite"):
        sp.UnigramTokenizer([("a", float("nan"))])


def test_unk_is_added_when_missing():
    tok = sp.UnigramTokenizer([("a", -1.0)])
    assert sp.UNK in tok.index


def test_byte_pieces_are_indexed():
    tok = sp.UnigramTokenizer(byte_vocab())
    assert len(tok.byte_ids) == 256


# ---- Viterbi segmentation ---------------------------------------------------------------

def test_prefers_highest_scoring_segmentation():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("abc")
    # Candidates for "▁abc": ["▁ab","c"] = -1.5-3 = -4.5 ; ["▁a","bc"] = -1-2 = -3 ;
    # ["▁","abc"] = -2-4 = -6 ; best is ["▁a","bc"] = -3.
    assert enc.pieces == [S + "a", "bc"]
    assert enc.score == pytest.approx(-3.0)


def test_score_is_sum_of_chosen_pieces():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("ab")
    expect = sum(tok.scores[i] for i in enc.ids)
    assert enc.score == pytest.approx(expect)


def test_single_word_uses_word_mark():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("a")
    assert enc.pieces == [S + "a"]


def test_multi_word_segments_each_word():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("a a")
    assert enc.pieces == [S + "a", S + "a"]


def test_viterbi_beats_greedy_longest_match():
    # Greedy longest-match would take "▁abc" (-10) as the first piece.
    # Viterbi finds "▁a" (-1) + "bc" (-1) = -2, which is strictly better.
    tok = sp.UnigramTokenizer([(S + "abc", -10.0), (S + "a", -1.0), ("bc", -1.0),
                               ("a", -3.0), ("b", -3.0), ("c", -3.0)])
    enc = tok.encode("abc")
    assert enc.pieces == [S + "a", "bc"]
    assert enc.score == pytest.approx(-2.0)


def test_empty_input_encodes_to_nothing():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("")
    assert enc.ids == [] and enc.pieces == []


def test_ids_match_piece_indices():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("abc ab")
    assert enc.ids == [tok.index[p] for p in enc.pieces]


# ---- byte fallback and unknowns -----------------------------------------------------------

def test_unknown_char_uses_byte_fallback_when_available():
    tok = sp.UnigramTokenizer(byte_vocab())
    enc = tok.encode("é")          # word mark is in vocab; é is 2 UTF-8 bytes
    assert enc.pieces == [S, "<0xC3>", "<0xA9>"]


def test_byte_fallback_round_trips_unknown_text():
    tok = sp.UnigramTokenizer(byte_vocab())
    text = "ab é"
    assert tok.decode(tok.encode(text).ids) == text


def test_unknown_without_bytes_maps_to_unk():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("z")          # leading ▁ is in vocab; z has no piece
    assert enc.ids == [tok.index[S], tok.unk_id]


def test_unk_decodes_to_visible_marker():
    tok = sp.UnigramTokenizer(base_vocab())
    assert "⁇" in tok.decode([tok.unk_id])


def test_unknown_multibyte_char_is_single_unk_without_bytes():
    tok = sp.UnigramTokenizer(base_vocab())
    enc = tok.encode("é")
    assert enc.ids.count(tok.unk_id) == 1


# ---- decode ---------------------------------------------------------------------------------

def test_round_trip_known_text():
    tok = sp.UnigramTokenizer(byte_vocab())
    for text in ["a", "ab abc", "cab", "a  b", "bc ca"]:
        assert tok.decode(tok.encode(text).ids) == text


def test_decode_strips_only_one_leading_space():
    tok = sp.UnigramTokenizer(byte_vocab())
    assert tok.decode(tok.encode(" a").ids) == " a"


def test_decode_rejects_out_of_range_id():
    tok = sp.UnigramTokenizer(base_vocab())
    with pytest.raises(sp.TokenizerError, match="out of range"):
        tok.decode([10_000])


def test_decode_rejects_negative_id():
    tok = sp.UnigramTokenizer(base_vocab())
    with pytest.raises(sp.TokenizerError):
        tok.decode([-1])


def test_encode_is_deterministic():
    tok = sp.UnigramTokenizer(byte_vocab())
    assert tok.encode("abc ab").ids == tok.encode("abc ab").ids


def test_longer_input_round_trips():
    tok = sp.UnigramTokenizer(byte_vocab())
    text = " ".join(["abc", "cab", "bca"] * 40)
    enc = tok.encode(text)
    assert tok.decode(enc.ids) == text
    assert len(enc.ids) > 0


def test_score_is_finite_for_encodable_input():
    tok = sp.UnigramTokenizer(byte_vocab())
    assert math.isfinite(tok.encode("abc").score)


if __name__ == "__main__":
    import pytest as _p
    code = _p.main([__file__, "-p", "no:cacheprovider", "-v", *sys.argv[1:]])
    if code == 0:
        print("ATLAS3-082-R2 PASS")
    raise SystemExit(code)
