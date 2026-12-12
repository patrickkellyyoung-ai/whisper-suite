"""Real tests for the BPE TokenizerAdapter (ATLAS-086).

Acceptance: "roundtrip & token ids match the reference tokenizer".

The reference is HuggingFace ``tokenizers``, trained here on a deterministic
corpus, saved to ``tokenizer.json`` and reloaded from that file, so it is
independent of ``BpeTokenizer`` (which is built only from the vocab + merges +
special-token names, the same data a GGUF carries). Both backends of
``BpeTokenizer`` are compared with it: ``tokenizers`` and the dependency-free
``pure`` fallback. The hand-written GPT-2 pre-tokenizer is also checked against
the real GPT-2 regex when the ``regex`` module is present, a seeded differential
fuzz compares all three implementations, a subprocess with ``tokenizers``
blocked proves the fallback really works alone, and a real GGUF written to disk
is read back through the ATLAS-048 extractor into a tokenizer.

Run: ``python tests/test_bpe_atlas086.py`` (prints the pass token) or
``python -m pytest tests/test_bpe_atlas086.py``.
"""

from __future__ import annotations

import importlib.util
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (str(ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from atlas.interfaces import TokenizerAdapter  # noqa: E402
from atlas.sources.gguf_source import GgufTensorSource, TokenizerMetadata, extract_tokenizer_metadata  # noqa: E402
from atlas.tokenizer.bpe import (  # noqa: E402
    BYTE_TO_CHAR,
    BpeTokenizer,
    TokenizerError,
    gpt2_split,
)
from test_gguf_tokenizer_atlas048 import U32, kv_scalar, kv_str, kv_str_array, write_gguf  # noqa: E402

BOS, EOS, IM, IM_EXTRA = "<|bos|>", "<|eos|>", "<|im|>", "<|im|>extra"
SPECIALS = [BOS, EOS, IM, IM_EXTRA]
HAS_REGEX = importlib.util.find_spec("regex") is not None
GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Hello, world! Don't panic: we're fine, they'll see; I'd go, he's here.",
    "def add(a, b):\n    return a + b  # adds two numbers\n\nprint(add(2, 40))",
    "Numbers: 0 1 22 333 4444 55555 3.14159 2,718,281 1e-9 0xDEADBEEF",
    "caf\u00e9 na\u00efve fa\u00e7ade \u00fcber \u00e5ngstr\u00f6m stra\u00dfe",
    "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8 \u4e2d\u6587\u6587\u672c \ud55c\uad6d\uc5b4 \u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0639\u0631\u0628\u064a",
    "tabs\tand\nnewlines\r\nand   multiple    spaces   ",
    "emoji \U0001f600 \U0001f680 \u2764\ufe0f and symbols @#$%^&*()_+-=[]{}|;:,.<>/?",
    "token tokens tokenize tokenization tokenizer tokenizers tokenised",
    "the the the the cat sat on the mat and the dog sat on the log",
]

TEXTS = [
    "", " ", "  ", "\n", "a", "hello", "Hello world", " leading space", "trailing space ", "two  spaces",
    "I don't think so, it's fine; they've gone.", "12345 67890", "price: $19.99!", "x = y + 1\n\ty = 2",
    "caf\u00e9 \u65e5\u672c\u8a9e \U0001f600", "line1\nline2\r\nline3\n\n\nend", "  indented\n    more",
    "...!?...", " ...", "'tis the season", "ALL CAPS and lower", "mixed\u00a0nbsp and\u3000ideographic space",
    "hello" + EOS + "world", BOS + "start", "end" + EOS, IM + IM_EXTRA, IM_EXTRA + IM, "a" + IM + "b" + IM_EXTRA + "c",
    "<|bos|><|eos|>", "<|not a special|>", "<|", "<|im|", "<|im|>ext", "lone \u0301 combining", "a\u0301b",
    "The quick brown fox jumps over the lazy dog. " * 20,
]

_STATE: Dict[str, Any] = {}


def fixture() -> Dict[str, Any]:
    """Train + save + reload the reference once; derive vocab/merges from it."""
    if _STATE:
        return _STATE
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=900, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(CORPUS * 8, trainer)
    tmp = Path(tempfile.mkdtemp(prefix="atlas086_"))
    path = tmp / "tokenizer.json"
    tk.save(str(path))
    ref = Tokenizer.from_file(str(path))  # reloaded from disk: independent of the trained object
    model = json.loads(path.read_text(encoding="utf-8"))["model"]
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    vocab = dict(model["vocab"])
    plain = Tokenizer(models.BPE(vocab=vocab, merges=[tuple(m.split(" ")) for m in merges]))
    plain.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    plain.decoder = decoders.ByteLevel()
    _STATE.update(ref=ref, plain=plain, vocab=vocab, merges=merges, tmp=tmp,
                  bos=vocab[BOS], eos=vocab[EOS], path=path)
    return _STATE


def make(backend: str, **kwargs: Any) -> BpeTokenizer:
    fx = fixture()
    return BpeTokenizer(fx["vocab"], fx["merges"], bos_token_id=fx["bos"], eos_token_id=fx["eos"],
                        special_tokens=SPECIALS, backend=backend, **kwargs)


def ref_ids(text: str) -> List[int]:
    return fixture()["ref"].encode(text, add_special_tokens=False).ids


def _raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type as exc:
        return exc
    raise AssertionError(f"expected {exc_type.__name__}")


# --- sanity of the reference itself (so a green run is meaningful) -----------

def test_reference_is_a_real_trained_bpe_with_merges_and_special_tokens():
    fx = fixture()
    assert len(fx["merges"]) > 200  # genuinely trained, not a toy rule list
    assert len(fx["vocab"]) == 256 + len(SPECIALS) + len(fx["merges"])  # byte chars + specials + one token per merge
    assert [fx["vocab"][s] for s in SPECIALS] == [0, 1, 2, 3]
    assert fx["path"].is_file() and fx["path"].stat().st_size > 10_000
    ids = ref_ids("The quick brown fox")
    assert len(ids) < len("The quick brown fox")  # merges actually compress the text
    assert ref_ids("a" + EOS + "b")[1] == fx["eos"]  # the reference parses specials in text


def test_both_backends_implement_the_tokenizer_adapter_interface():
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        assert isinstance(tok, TokenizerAdapter) and tok.backend_name == backend
        assert tok.eos_token_id() == fixture()["eos"] and tok.bos_token_id() == fixture()["bos"]
        assert tok.vocab_size == len(fixture()["vocab"])
    assert make("auto").backend_name == "tokenizers"  # the library is installed here


# --- acceptance: token ids match the reference -------------------------------

def test_pure_backend_token_ids_match_the_reference_exactly():
    tok = make("pure")
    for text in TEXTS:
        assert tok.encode(text) == ref_ids(text), repr(text)


def test_tokenizers_backend_token_ids_match_the_reference_exactly():
    tok = make("tokenizers")
    for text in TEXTS:
        assert tok.encode(text) == ref_ids(text), repr(text)


def test_corpus_sentences_compress_and_match_on_both_backends():
    pure, hf = make("pure"), make("tokenizers")
    for text in CORPUS:
        expected = ref_ids(text)
        assert pure.encode(text) == expected == hf.encode(text), repr(text)
    assert sum(len(ref_ids(t)) for t in CORPUS) < sum(len(t.encode("utf-8")) for t in CORPUS)


# --- acceptance: roundtrip ----------------------------------------------------

def test_roundtrip_is_exact_on_both_backends():
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        for text in TEXTS:
            assert tok.decode(tok.encode(text)) == text, (backend, repr(text))


def test_decode_matches_the_reference_decoder():
    ref = fixture()["ref"]
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        for text in TEXTS:
            ids = ref_ids(text)
            assert tok.decode(ids) == ref.decode(ids, skip_special_tokens=False), (backend, repr(text))
            assert tok.decode(ids, skip_special=True) == ref.decode(ids, skip_special_tokens=True), (backend, repr(text))


def test_decode_of_ids_that_split_a_multibyte_character_matches_the_reference():
    ref = fixture()["ref"]
    ids = ref_ids("\U0001f600\u65e5\u672c")
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        for cut in range(1, len(ids)):
            assert tok.decode(ids[:cut]) == ref.decode(ids[:cut]), (backend, cut)


# --- BOS / EOS ----------------------------------------------------------------

def test_bos_eos_flags_defaults_and_overrides():
    fx = fixture()
    for backend in ("pure", "tokenizers"):
        plain = make(backend)
        body = ref_ids("hello world")
        assert plain.encode("hello world") == body
        assert plain.encode("hello world", add_bos=True) == [fx["bos"]] + body
        assert plain.encode("hello world", add_eos=True) == body + [fx["eos"]]
        assert plain.encode("hello world", add_bos=True, add_eos=True) == [fx["bos"]] + body + [fx["eos"]]
        wrapping = make(backend, add_bos=True, add_eos=True)
        assert wrapping.encode("hello world") == [fx["bos"]] + body + [fx["eos"]]
        assert wrapping.encode("hello world", add_bos=False, add_eos=False) == body  # per-call override
        assert plain.encode("", add_bos=True, add_eos=True) == [fx["bos"], fx["eos"]]
        assert wrapping.decode(wrapping.encode("hello world"), skip_special=True) == "hello world"
        assert wrapping.decode(wrapping.encode("hello world")) == BOS + "hello world" + EOS


def test_asking_for_bos_or_eos_without_configuring_one_is_an_error():
    fx = fixture()
    tok = BpeTokenizer(fx["vocab"], fx["merges"], backend="pure")  # no bos/eos ids
    assert tok.bos_token_id() is None and tok.eos_token_id() is None
    assert "no bos_token_id" in _raises(TokenizerError, tok.encode, "x", add_bos=True).message
    assert "no eos_token_id" in _raises(TokenizerError, tok.encode, "x", add_eos=True).message
    assert tok.encode("x") == tok.encode("x", add_bos=False, add_eos=False)


# --- special tokens -----------------------------------------------------------

def test_special_tokens_in_text_become_single_ids_leftmost_longest():
    fx = fixture()
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        assert tok.encode(IM_EXTRA) == [fx["vocab"][IM_EXTRA]]  # longest wins over the shorter prefix special
        assert tok.encode(IM + "extra") == [fx["vocab"][IM_EXTRA]]
        assert tok.encode("a" + EOS + "b")[1] == fx["eos"]
        assert tok.encode(BOS + EOS) == [fx["bos"], fx["eos"]]
        assert tok.special_tokens == {s: fx["vocab"][s] for s in SPECIALS}


def test_parse_special_false_tokenizes_special_strings_as_plain_text():
    plain_ref = fixture()["plain"]
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        for text in ("hello" + EOS + "world", BOS, IM_EXTRA, "a" + IM + "b"):
            expected = plain_ref.encode(text, add_special_tokens=False).ids
            got = tok.encode(text, parse_special=False)
            assert got == expected, (backend, repr(text))
            assert fixture()["eos"] not in got and fixture()["bos"] not in got
            assert tok.decode(got) == text  # still lossless
        assert tok.encode(EOS, parse_special=False) != tok.encode(EOS)


def test_special_tokens_are_bypassed_by_merge_rules_and_decode_verbatim():
    tok = make("pure")
    ids = tok.encode("x" + IM + "y")
    assert ids.count(fixture()["vocab"][IM]) == 1
    assert tok.decode(ids) == "x" + IM + "y"
    assert tok.decode(ids, skip_special=True) == "xy"


# --- pre-tokenizer ------------------------------------------------------------

def test_gpt2_split_known_cases():
    assert gpt2_split("Hello world") == ["Hello", " world"]
    assert gpt2_split("can't stop") == ["can", "'t", " stop"]
    assert gpt2_split("12 345") == ["12", " 345"]
    assert gpt2_split("  x") == [" ", " x"]
    assert gpt2_split("x  ") == ["x", "  "]
    assert gpt2_split("a\n\nb") == ["a", "\n", "\n", "b"]
    assert gpt2_split("...!") == ["...!"] and gpt2_split(" ...") == [" ..."]
    assert gpt2_split("'tis") == ["'t", "is"] and gpt2_split("") == []
    assert "".join(gpt2_split("any \U0001f600 text\t\n here")) == "any \U0001f600 text\t\n here"  # lossless


def test_gpt2_split_matches_the_real_gpt2_regex_on_hand_picked_and_fuzzed_text():
    if not HAS_REGEX:
        return
    import regex

    pattern = regex.compile(GPT2_PATTERN)
    for text in TEXTS + CORPUS:
        assert gpt2_split(text) == pattern.findall(text), repr(text)
    rng = random.Random(8601)
    for _ in range(3000):
        text = _random_text(rng, specials=False)
        assert gpt2_split(text) == pattern.findall(text), repr(text)


# --- differential fuzz --------------------------------------------------------

_PIECES = ["a", "B", "z", "e", "\u00e9", "\u00df", "\u65e5", "\u672c", "\u8a9e", "\u0663", "5", "0", "9", " ", "  ", "   ",
           "\t", "\n", "\r\n", "\n\n", "!", "?", ".", ",", "'", "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "-", "_", "$",
           "(", ")", "\U0001f600", "\u00a0", "\u3000", "\u2160", "\u00b2", "\u0301", "tokens", "the", "hello", "world"]


def _random_text(rng: random.Random, specials: bool = True) -> str:
    pieces = _PIECES + ([BOS, EOS, IM, IM_EXTRA, "<|", "|>"] if specials else [])
    return "".join(rng.choice(pieces) for _ in range(rng.randint(0, 24)))


def test_differential_fuzz_pure_tokenizers_and_reference_agree_on_every_string():
    pure, hf = make("pure"), make("tokenizers")
    rng = random.Random(86086)
    for n in range(600):
        text = _random_text(rng)
        expected = ref_ids(text)
        assert hf.encode(text) == expected, (n, repr(text), "tokenizers backend")
        assert pure.encode(text) == expected, (n, repr(text), "pure backend")
        assert pure.decode(expected) == text and hf.decode(expected) == text, (n, repr(text), "roundtrip")


def test_every_single_byte_character_roundtrips_and_matches():
    pure = make("pure")
    for cp in list(range(0x20, 0x250)) + [0x3000, 0x65e5, 0x1f600]:
        text = chr(cp)
        assert pure.encode(text) == ref_ids(text), hex(cp)
        assert pure.decode(pure.encode(text)) == text, hex(cp)


def test_large_text_matches_and_pure_stays_reasonably_fast():
    rng = random.Random(7)
    words = ["token", "the", "quick", "brown", "fox", "caf\u00e9", "\u65e5\u672c", "123", "don't", "...", "\n"]
    letters = "abcdefghijklmnopqrstuvwxyz\u00e9\u00fc"

    def word() -> str:  # one in three words is random, so the per-word cache cannot do all the work
        if rng.random() < 0.33:
            return "".join(rng.choice(letters) for _ in range(rng.randint(3, 12)))
        return rng.choice(words)

    text = " ".join(word() for _ in range(30000))
    assert len(text) > 150_000
    import time
    pure = make("pure")
    started = time.perf_counter()
    got = pure.encode(text)
    elapsed = time.perf_counter() - started
    assert got == ref_ids(text) == make("tokenizers").encode(text)
    assert pure.decode(got) == text
    assert elapsed < 20.0, f"pure encode took {elapsed:.1f}s"


# --- the fallback really works without `tokenizers` ----------------------------

def test_pure_fallback_works_in_a_process_where_tokenizers_cannot_be_imported():
    fx = fixture()
    texts = [t for t in TEXTS if len(t) < 200]
    payload = {"vocab": fx["vocab"], "merges": fx["merges"], "bos": fx["bos"], "eos": fx["eos"],
               "specials": SPECIALS, "texts": texts, "expected": [ref_ids(t) for t in texts]}
    path = fx["tmp"] / "payload.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    code = (
        "import sys, json\n"
        "sys.modules['tokenizers'] = None  # any import of it now raises ImportError\n"
        "sys.path.insert(0, %r)\n"
        "from atlas.tokenizer.bpe import BpeTokenizer, TokenizerError\n"
        "p = json.load(open(%r, encoding='utf-8'))\n"
        "mk = lambda b: BpeTokenizer(p['vocab'], p['merges'], bos_token_id=p['bos'], eos_token_id=p['eos'], special_tokens=p['specials'], backend=b)\n"
        "auto = mk('auto')\n"
        "try:\n"
        "    mk('tokenizers'); forced = 'no error'\n"
        "except TokenizerError as e:\n"
        "    forced = 'raised'\n"
        "ok = all(auto.encode(t) == ids and auto.decode(ids) == t for t, ids in zip(p['texts'], p['expected']))\n"
        "print(json.dumps({'backend': auto.backend_name, 'forced': forced, 'all_match': ok, 'n': len(p['texts'])}))\n"
    ) % (str(ROOT), str(path))
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-500:]
    info = json.loads(out.stdout.strip().splitlines()[-1])
    assert info == {"backend": "pure", "forced": "raised", "all_match": True, "n": len(texts)}, info


# --- end to end from a real GGUF file ------------------------------------------

def test_tokenizer_built_from_a_real_gguf_matches_the_reference():
    fx = fixture()
    vocab = fx["vocab"]
    tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    assert [vocab[t] for t in tokens] == list(range(len(tokens)))  # GGUF needs index == id
    with tempfile.TemporaryDirectory() as tmp:
        gguf = write_gguf(Path(tmp) / "bpe.gguf", [
            kv_str("general.architecture", "llama"),
            kv_str("tokenizer.ggml.model", "gpt2"),
            kv_str_array("tokenizer.ggml.tokens", tokens),
            kv_str_array("tokenizer.ggml.merges", fx["merges"]),
            kv_scalar("tokenizer.ggml.bos_token_id", U32, fx["bos"]),
            kv_scalar("tokenizer.ggml.eos_token_id", U32, fx["eos"]),
        ])
        with GgufTensorSource(gguf) as src:
            meta = extract_tokenizer_metadata(src)
        assert meta.present and meta.model == "gpt2" and meta.vocab_size == len(tokens)
        for backend in ("pure", "tokenizers"):
            tok = BpeTokenizer.from_tokenizer_metadata(meta, special_tokens=SPECIALS, backend=backend)
            assert (tok.bos_token_id(), tok.eos_token_id()) == (fx["bos"], fx["eos"])
            for text in TEXTS:
                assert tok.encode(text) == ref_ids(text), (backend, repr(text))
                assert tok.decode(tok.encode(text)) == text


def test_from_tokenizer_metadata_rejects_a_source_without_vocab_or_merges():
    absent = TokenizerMetadata(present=False)
    assert "no embedded tokenizer" in _raises(TokenizerError, BpeTokenizer.from_tokenizer_metadata, absent).message
    no_merges = TokenizerMetadata(present=True, tokens=["a"], merges=None)
    assert "no BPE merges" in _raises(TokenizerError, BpeTokenizer.from_tokenizer_metadata, no_merges).message
    dup = TokenizerMetadata(present=True, tokens=["a", "a"], merges=[])
    assert "duplicate" in _raises(TokenizerError, BpeTokenizer.from_tokenizer_metadata, dup).message


# --- validation: bad inputs are refused, not tokenized subtly wrong ------------

def test_vocabulary_must_cover_all_256_byte_characters():
    fx = fixture()
    vocab = dict(fx["vocab"])
    del vocab[BYTE_TO_CHAR[65]]  # drop "A"
    for backend in ("pure", "tokenizers"):
        exc = _raises(TokenizerError, BpeTokenizer, vocab, [], backend=backend)
        assert "byte-level characters" in exc.message and "first byte 65" in exc.cause


def test_malformed_merges_are_rejected():
    vocab = dict(fixture()["vocab"])
    for bad, why in ((["onlyone"], "exactly two"), (["a b c"], "exactly two"), ([""], "exactly two"),
                     (["a  b"], "exactly two"), ([5], "must be"), ([("a",)], "exactly two")):
        for backend in ("pure", "tokenizers"):
            assert why in _raises(TokenizerError, BpeTokenizer, vocab, [bad[0]], backend=backend).message, (bad, backend)
    # a well-formed pair whose concatenation is not a vocabulary token must also be refused
    chars = [BYTE_TO_CHAR[b] for b in range(256)]
    left, right = next((a, b) for a in chars for b in chars if a + b not in vocab)
    exc = _raises(TokenizerError, BpeTokenizer, vocab, [f"{left} {right}"], backend="pure")
    assert "merge result is not in the vocabulary" in exc.message
    assert BpeTokenizer(vocab, [f"{chars[0]} {chars[1]}"][:0], backend="pure").encode("x")  # no merges at all is legal


def test_bos_eos_and_special_tokens_must_exist_in_the_vocabulary():
    fx = fixture()
    big = max(fx["vocab"].values()) + 1000
    assert "bos_token_id is not in" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], bos_token_id=big).message
    assert "eos_token_id is not in" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], eos_token_id=-1).message
    for bad in (True, "1", 1.5):
        assert "must be an integer" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], bos_token_id=bad).message
    assert "not in the vocabulary" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], special_tokens=["<|nope|>"]).message
    assert "non-empty strings" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], special_tokens=[""]).message


def test_vocab_shape_errors_duplicate_ids_and_bad_options():
    fx = fixture()
    assert "non-empty mapping" in _raises(TokenizerError, BpeTokenizer, {}, []).message
    assert "non-empty mapping" in _raises(TokenizerError, BpeTokenizer, ["a"], []).message
    dup = dict(fx["vocab"])
    dup["zzz-dup"] = 0
    assert "share one id" in _raises(TokenizerError, BpeTokenizer, dup, []).message
    bad = dict(fx["vocab"])
    bad["neg"] = -4
    exc = _raises(TokenizerError, BpeTokenizer, bad, [])
    assert "non-negative int" in exc.message and "'neg': -4" in exc.cause
    assert "unsupported pre-tokenizer" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], pretokenizer="llama3").message
    assert "unknown backend" in _raises(TokenizerError, BpeTokenizer, fx["vocab"], fx["merges"], backend="gpu").message


def test_encode_and_decode_reject_bad_arguments():
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        for junk in (None, 5, b"bytes", ["a"]):
            _raises(TypeError, tok.encode, junk)
        assert "lone surrogate" in _raises(TokenizerError, tok.encode, "bad \ud800 text").message
        big = max(fixture()["vocab"].values()) + 1
        assert "not in the vocabulary" in _raises(TokenizerError, tok.decode, [big]).message
        assert "not in the vocabulary" in _raises(TokenizerError, tok.decode, [-1]).message
        for junk in (True, "5", 1.0, None):
            assert "must be integers" in _raises(TokenizerError, tok.decode, [junk]).message
        assert tok.decode([]) == ""


def test_encoding_is_deterministic_and_results_are_not_shared_state():
    for backend in ("pure", "tokenizers"):
        tok = make(backend)
        first = tok.encode("the cat sat on the mat")
        first.append(999999)
        first.clear()
        assert tok.encode("the cat sat on the mat") == ref_ids("the cat sat on the mat")
        again = tok.encode("the cat sat on the mat")
        assert again == ref_ids("the cat sat on the mat")


# --- runner -------------------------------------------------------------------

def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tests = sorted((n, f) for n, f in globals().items() if n.startswith("test_") and callable(f))
    failed: List[str] = []
    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
        except Exception as exc:
            failed.append(name)
            print(f"  [FAIL] {name}: {type(exc).__name__}: {str(exc)[:300]}")
    if not HAS_REGEX:
        print("  note: 'regex' module absent; pre-tokenizer oracle test was skipped")
    if failed:
        print(f"ATLAS-086 FAIL {len(failed)}/{len(tests)}: {', '.join(failed)}")
        return 1
    print(f"ATLAS-086 PASS: {len(tests)}/{len(tests)} BPE tokenizer tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
