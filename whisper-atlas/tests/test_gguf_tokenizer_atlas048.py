"""Real tests for the GGUF embedded tokenizer extractor (ATLAS-048).

Builds genuine GGUF v3 files (header, typed KV metadata incl. string/float
arrays, one tensor, aligned data) and reads them back through the real
``GgufTensorSource`` parser. The golden fixtures carry no tokenizer, so they
serve as the real "absent" case.

Run: ``python tests/test_gguf_tokenizer_atlas048.py`` (prints the pass token)
or ``python -m pytest tests/test_gguf_tokenizer_atlas048.py``.
"""

from __future__ import annotations

import hashlib
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas.errors import InvalidModelError  # noqa: E402
from atlas.sources.gguf_source import (  # noqa: E402
    GgufTensorSource,
    TokenizerMetadata,
    extract_tokenizer_metadata,
)

GOLDEN = ROOT / "fixtures" / "golden_llama_tiny"

# GGUF metadata value type ids
U32, I32, F32, STR, ARR, U64, F64 = 4, 5, 6, 8, 9, 10, 12


# --- a real GGUF v3 writer ---------------------------------------------------

def _s(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _scalar(vtype: int, value) -> bytes:
    fmt = {U32: "<I", I32: "<i", F32: "<f", U64: "<Q", F64: "<d"}[vtype]
    return struct.pack(fmt, value)


def kv_str(key: str, value: str) -> bytes:
    return _s(key) + struct.pack("<I", STR) + _s(value)


def kv_scalar(key: str, vtype: int, value) -> bytes:
    return _s(key) + struct.pack("<I", vtype) + _scalar(vtype, value)


def kv_str_array(key: str, items) -> bytes:
    body = b"".join(_s(i) for i in items)
    return _s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", STR, len(items)) + body


def kv_num_array(key: str, vtype: int, items) -> bytes:
    body = b"".join(_scalar(vtype, i) for i in items)
    return _s(key) + struct.pack("<I", ARR) + struct.pack("<IQ", vtype, len(items)) + body


def write_gguf(path: Path, kvs, alignment: int = 32) -> Path:
    """Header + KVs + one F32[4] tensor, data aligned: a file the parser accepts."""
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kvs))
    head += b"".join(kvs)
    head += _s("w") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    pad = (-len(head)) % alignment
    path.write_bytes(head + b"\x00" * pad + struct.pack("<4f", 1.0, 2.0, 3.0, 4.0))
    return path


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


BPE_TOKENS = ["<s>", "</s>", "<unk>", "Ġthe", "Ġcat", "h", "e", "l", "o", "he", "ll", "hello", "café", "日本", "\U0001f600"]
BPE_MERGES = ["h e", "l l", "he ll", "hell o", "Ġ t"]


def _bpe_file(tmp: Path, name: str = "bpe.gguf", **overrides) -> Path:
    kvs = [
        kv_str("general.architecture", "llama"),
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str_array("tokenizer.ggml.tokens", overrides.get("tokens", BPE_TOKENS)),
        kv_str_array("tokenizer.ggml.merges", BPE_MERGES),
        kv_scalar("tokenizer.ggml.bos_token_id", U32, overrides.get("bos", 0)),
        kv_scalar("tokenizer.ggml.eos_token_id", U32, overrides.get("eos", 1)),
    ]
    return write_gguf(tmp / name, kvs)


# --- extraction when present (the acceptance test) ---------------------------

def test_extracts_full_bpe_tokenizer_exactly():
    with tempfile.TemporaryDirectory() as tmp:
        f = _bpe_file(Path(tmp))
        with GgufTensorSource(f) as src:
            tok = extract_tokenizer_metadata(src)
        assert isinstance(tok, TokenizerMetadata) and tok.present
        assert tok.model == "gpt2"
        assert tok.tokens == BPE_TOKENS  # order and unicode preserved exactly
        assert tok.merges == BPE_MERGES
        assert tok.scores is None  # BPE file carries no scores key
        assert (tok.bos_token_id, tok.eos_token_id) == (0, 1)
        assert tok.vocab_size == len(BPE_TOKENS)


def test_extracts_sentencepiece_style_tokenizer_with_scores_and_no_merges():
    tokens = ["<unk>", "<s>", "</s>", "▁hello", "▁world", "▁"]
    scores = [0.0, 0.0, 0.0, -1.5, -2.25, -3.0]  # exactly representable in float32
    with tempfile.TemporaryDirectory() as tmp:
        f = write_gguf(Path(tmp) / "sp.gguf", [
            kv_str("tokenizer.ggml.model", "llama"),
            kv_str_array("tokenizer.ggml.tokens", tokens),
            kv_num_array("tokenizer.ggml.scores", F32, scores),
            kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
            kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
        ])
        tok = extract_tokenizer_metadata(f)
        assert tok.present and tok.model == "llama"
        assert tok.tokens == tokens
        assert tok.scores == scores
        assert tok.merges is None
        assert (tok.bos_token_id, tok.eos_token_id) == (1, 2)


def test_scores_round_trip_float32_precision_and_float64_arrays():
    tokens = ["a", "b", "c"]
    with tempfile.TemporaryDirectory() as tmp:
        f32 = write_gguf(Path(tmp) / "a.gguf", [
            kv_str_array("tokenizer.ggml.tokens", tokens),
            kv_num_array("tokenizer.ggml.scores", F32, [0.1, -7.7, 123.456]),
        ])
        got = extract_tokenizer_metadata(f32).scores
        assert got == [struct.unpack("<f", struct.pack("<f", v))[0] for v in (0.1, -7.7, 123.456)]
        f64 = write_gguf(Path(tmp) / "b.gguf", [
            kv_str_array("tokenizer.ggml.tokens", tokens),
            kv_num_array("tokenizer.ggml.scores", F64, [0.1, -7.7, 123.456]),
        ])
        assert extract_tokenizer_metadata(f64).scores == [0.1, -7.7, 123.456]


def test_special_token_ids_accept_u32_i32_and_u64_storage():
    with tempfile.TemporaryDirectory() as tmp:
        for vtype in (U32, I32, U64):
            f = write_gguf(Path(tmp) / f"ids{vtype}.gguf", [
                kv_str_array("tokenizer.ggml.tokens", BPE_TOKENS),
                kv_scalar("tokenizer.ggml.bos_token_id", vtype, 0),
                kv_scalar("tokenizer.ggml.eos_token_id", vtype, len(BPE_TOKENS) - 1),
            ])
            tok = extract_tokenizer_metadata(f)
            assert (tok.bos_token_id, tok.eos_token_id) == (0, len(BPE_TOKENS) - 1), vtype
            assert type(tok.bos_token_id) is int


def test_missing_optional_keys_stay_none_but_present_keys_are_kept():
    with tempfile.TemporaryDirectory() as tmp:
        f = write_gguf(Path(tmp) / "min.gguf", [
            kv_str_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
            kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
        ])
        tok = extract_tokenizer_metadata(f)
        assert tok.present and tok.tokens == ["a", "b", "c"]
        assert tok.eos_token_id == 2
        assert tok.bos_token_id is None and tok.scores is None and tok.merges is None and tok.model is None


# --- absence ----------------------------------------------------------------

def test_real_golden_fixtures_report_no_tokenizer_without_raising():
    for name in ("model_f32.gguf", "model_q8_0.gguf"):
        tok = extract_tokenizer_metadata(GOLDEN / name)
        assert tok.present is False
        assert tok.tokens is None and tok.scores is None and tok.merges is None
        assert tok.bos_token_id is None and tok.eos_token_id is None and tok.model is None
        assert tok.vocab_size == 0


def test_ids_without_a_vocabulary_are_reported_but_not_present():
    with tempfile.TemporaryDirectory() as tmp:
        f = write_gguf(Path(tmp) / "ids_only.gguf", [
            kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
            kv_scalar("tokenizer.ggml.eos_token_id", U32, 2),
        ])
        tok = extract_tokenizer_metadata(f)
        assert tok.present is False
        assert (tok.bos_token_id, tok.eos_token_id) == (1, 2)  # no vocab, so no range check


# --- inconsistent tokenizers are corrupt files ------------------------------

def _expect_invalid(kvs, why):
    with tempfile.TemporaryDirectory() as tmp:
        f = write_gguf(Path(tmp) / "bad.gguf", kvs)
        try:
            extract_tokenizer_metadata(f)
        except InvalidModelError as exc:
            assert why in str(exc.cause), f"wanted {why!r} in cause, got {exc.cause!r}"
            return
        raise AssertionError(f"expected InvalidModelError ({why})")


def test_scores_length_mismatch_is_invalid():
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
        kv_num_array("tokenizer.ggml.scores", F32, [0.0, 1.0]),
    ], "2 entries but the vocabulary has 3")


def test_special_id_outside_vocabulary_is_invalid():
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
        kv_scalar("tokenizer.ggml.bos_token_id", U32, 3),
    ], "outside the vocabulary of 3")
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a", "b", "c"]),
        kv_scalar("tokenizer.ggml.eos_token_id", U32, 99999),
    ], "tokenizer.ggml.eos_token_id=99999")


def test_negative_id_is_invalid():
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a", "b"]),
        kv_scalar("tokenizer.ggml.bos_token_id", I32, -1),
    ], "must be non-negative")


def test_empty_vocabulary_is_invalid():
    _expect_invalid([kv_str_array("tokenizer.ggml.tokens", [])], "present but empty")


def test_wrong_value_types_are_invalid():
    _expect_invalid([kv_str("tokenizer.ggml.tokens", "not an array")], "must be an array")
    _expect_invalid([kv_num_array("tokenizer.ggml.tokens", U32, [1, 2])], "tokens[0] must be a string")
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a"]),
        kv_str_array("tokenizer.ggml.scores", ["x"]),
    ], "scores[0] must be a number")
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a"]),
        kv_num_array("tokenizer.ggml.merges", U32, [7]),
    ], "merges[0] must be a string")
    _expect_invalid([
        kv_str_array("tokenizer.ggml.tokens", ["a"]),
        kv_str("tokenizer.ggml.bos_token_id", "0"),
    ], "must be an integer id")
    _expect_invalid([kv_scalar("tokenizer.ggml.model", U32, 5)], "must be a string")


def test_bool_is_not_accepted_as_an_id_or_score():
    meta = {"tokenizer.ggml.tokens": ["a", "b"], "tokenizer.ggml.bos_token_id": True}
    try:
        extract_tokenizer_metadata(meta)
    except InvalidModelError:
        pass
    else:
        raise AssertionError("bool id must be rejected")
    meta = {"tokenizer.ggml.tokens": ["a", "b"], "tokenizer.ggml.scores": [True, 0.0]}
    try:
        extract_tokenizer_metadata(meta)
    except InvalidModelError:
        pass
    else:
        raise AssertionError("bool score must be rejected")


# --- plumbing: sources, handles, copies, no weight duplication ---------------

def test_accepts_open_source_path_and_plain_mapping_equivalently():
    with tempfile.TemporaryDirectory() as tmp:
        f = _bpe_file(Path(tmp))
        with GgufTensorSource(f) as src:
            via_source = extract_tokenizer_metadata(src)
            via_method = src.tokenizer_metadata()
            via_mapping = extract_tokenizer_metadata(src.metadata())
        via_path = extract_tokenizer_metadata(f)
        via_str = extract_tokenizer_metadata(str(f))
        assert via_source == via_method == via_mapping == via_path == via_str


def test_path_input_releases_the_file_handle():
    """On Windows a still-mapped GGUF cannot be deleted: deleting proves close()."""
    with tempfile.TemporaryDirectory() as tmp:
        f = _bpe_file(Path(tmp))
        extract_tokenizer_metadata(f)
        f.unlink()
        assert not f.exists()


def test_open_source_is_left_open_and_usable():
    with tempfile.TemporaryDirectory() as tmp:
        f = _bpe_file(Path(tmp))
        with GgufTensorSource(f) as src:
            extract_tokenizer_metadata(src)
            view = src.read_tensor_view("w")
            assert bytes(view) == struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
            view.release()


def test_returned_lists_are_copies_not_aliases_of_source_metadata():
    with tempfile.TemporaryDirectory() as tmp:
        f = _bpe_file(Path(tmp))
        with GgufTensorSource(f) as src:
            tok = src.tokenizer_metadata()
            tok.tokens.append("MUTATED")
            tok.merges.clear()
            again = src.tokenizer_metadata()
            assert again.tokens == BPE_TOKENS and again.merges == BPE_MERGES


def test_extraction_never_modifies_or_duplicates_the_gguf():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        f = _bpe_file(root)
        before_hash, before_files = _sha(f), sorted(p.name for p in root.iterdir())
        extract_tokenizer_metadata(f)
        with GgufTensorSource(f) as src:
            src.tokenizer_metadata()
        assert _sha(f) == before_hash
        assert sorted(p.name for p in root.iterdir()) == before_files


def test_real_golden_fixture_is_untouched_by_extraction():
    path = GOLDEN / "model_f32.gguf"
    before = _sha(path)
    extract_tokenizer_metadata(path)
    assert _sha(path) == before


def test_realistic_32k_vocabulary_extracts_correctly_and_quickly():
    n = 32000
    tokens = [f"▁tok{i}" for i in range(n)]
    scores = [-float(i % 1024) / 8.0 for i in range(n)]  # exact in float32
    with tempfile.TemporaryDirectory() as tmp:
        f = write_gguf(Path(tmp) / "big.gguf", [
            kv_str("tokenizer.ggml.model", "llama"),
            kv_str_array("tokenizer.ggml.tokens", tokens),
            kv_num_array("tokenizer.ggml.scores", F32, scores),
            kv_scalar("tokenizer.ggml.bos_token_id", U32, 1),
            kv_scalar("tokenizer.ggml.eos_token_id", U32, n - 1),
        ])
        started = time.perf_counter()
        tok = extract_tokenizer_metadata(f)
        elapsed = time.perf_counter() - started
        assert tok.vocab_size == n and tok.tokens == tokens and tok.scores == scores
        assert tok.eos_token_id == n - 1
        assert elapsed < 10.0, f"32k vocab took {elapsed:.2f}s"


def test_summary_is_compact_and_json_safe():
    import json
    with tempfile.TemporaryDirectory() as tmp:
        tok = extract_tokenizer_metadata(_bpe_file(Path(tmp)))
        summary = tok.to_summary()
        assert summary == {
            "present": True, "model": "gpt2", "vocab_size": len(BPE_TOKENS), "has_scores": False,
            "merge_count": len(BPE_MERGES), "bos_token_id": 0, "eos_token_id": 1,
        }
        json.dumps(summary)


def test_unsupported_source_type_is_a_type_error():
    try:
        extract_tokenizer_metadata(12345)
    except TypeError:
        return
    raise AssertionError("expected TypeError")


# --- runner -----------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")
    if failed:
        print(f"ATLAS-048 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-048 PASS: {len(tests)}/{len(tests)} GGUF tokenizer extractor tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
