"""ATLAS3-081 tests: native GGUF byte-level BPE tokenizer.

Expected IDs are derived by hand from the toy vocabulary below, not copied
from the implementation output.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atlas.native.text.bpe_tokenizer import decode, encode, tokenizer_from_metadata  # noqa: E402
from atlas.sources.gguf_source import TokenizerMetadata  # noqa: E402
from atlas.tokenizer.bpe import TokenizerError  # noqa: E402

def _bytes_to_unicode():
    """GPT-2 byte-level alphabet: every byte maps to one printable char (space -> U+0120)."""
    keep = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1))
            + list(range(ord("\xae"), ord("\xff") + 1)))
    mapping, extra = {}, 0
    for b in range(256):
        if b in keep:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


_BYTE_CHARS = [_bytes_to_unicode()[b] for b in range(256)]
TOKENS = _BYTE_CHARS + ["he", "ll", "hell", "hello", "\u0120w"]
MERGES = ["h e", "l l", "he ll", "hell o", "\u0120 w"]
ID = {tok: i for i, tok in enumerate(TOKENS)}


def _meta(model="gpt2", tokens=TOKENS, merges=MERGES):
    return {
        "tokenizer.ggml.model": model,
        "tokenizer.ggml.tokens": list(tokens),
        "tokenizer.ggml.merges": list(merges),
    }


def test_merges_apply_in_rank_order():
    tok = tokenizer_from_metadata(_meta())
    assert encode(tok, "hello") == [ID["hello"]]


def test_space_word_uses_byte_level_space_token():
    tok = tokenizer_from_metadata(_meta())
    # " world" -> "Ġw" (merged) then o, r, l, d
    want = [ID["hello"], ID["Ġw"], ID["o"], ID["r"], ID["l"], ID["d"]]
    assert encode(tok, "hello world") == want


def test_round_trip_and_empty():
    tok = tokenizer_from_metadata(_meta())
    assert decode(tok, encode(tok, "hello world")) == "hello world"
    assert encode(tok, "") == []


def test_spm_tokenizer_is_rejected():
    try:
        tokenizer_from_metadata(_meta(model="llama"))
    except TokenizerError:
        return
    raise AssertionError("SentencePiece model must not be built as byte-level BPE")


def test_missing_tokenizer_is_rejected():
    try:
        tokenizer_from_metadata({})
    except TokenizerError:
        return
    raise AssertionError("empty metadata must raise")


def test_golden_tiny_gguf_has_no_tokenizer():
    path = ROOT / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    if not path.exists():
        return
    try:
        tokenizer_from_metadata(str(path))
    except TokenizerError:
        return
    raise AssertionError("golden fixture carries no tokenizer; loader must refuse it")


def test_no_llama_server_or_subprocess_in_module():
    src = (ROOT / "atlas" / "native" / "text" / "bpe_tokenizer.py").read_text(encoding="utf-8")
    for banned in ("llama-server", "llama_server", "subprocess", "urllib", "requests"):
        assert banned not in src, banned


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print("PASS", fn.__name__)
    print(f"ALL PASS: {len(tests)} tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
