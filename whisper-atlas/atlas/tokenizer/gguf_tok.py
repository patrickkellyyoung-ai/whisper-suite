"""GGUF-embedded byte-level BPE tokenizer (ATLAS-087).

Builds a runnable tokenizer straight from the metadata inside a GGUF file:

    tokenizer.ggml.model       must be "gpt2" (byte-level BPE); anything else is refused
    tokenizer.ggml.tokens      id -> token string (GPT-2 byte-to-unicode alphabet)
    tokenizer.ggml.merges      ranked "left right" merge rules
    tokenizer.ggml.token_type  optional; 3=control / 4=user-defined are matched verbatim in text
    tokenizer.ggml.pre         pre-tokenizer family: gpt-2 | qwen2 | llama-bpe (unknown -> error)
    tokenizer.ggml.{bos,eos,unknown}_token_id   optional special ids

No weights are read. Encoding is lossless for any text (all 256 bytes are required to be
in the vocabulary, or the file is rejected), and ``decode(encode(s)) == s``.

Needs the third-party ``regex`` module for the Unicode-property pre-tokenizer patterns.

Pass token on self-test: ATLAS-087 PASS
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

try:
    import regex as _re
except ImportError:  # pragma: no cover
    _re = None

KEY_MODEL = "tokenizer.ggml.model"
KEY_TOKENS = "tokenizer.ggml.tokens"
KEY_MERGES = "tokenizer.ggml.merges"
KEY_TYPES = "tokenizer.ggml.token_type"
KEY_PRE = "tokenizer.ggml.pre"
KEY_BOS = "tokenizer.ggml.bos_token_id"
KEY_EOS = "tokenizer.ggml.eos_token_id"
KEY_UNK = "tokenizer.ggml.unknown_token_id"

TYPE_NORMAL, TYPE_UNKNOWN, TYPE_CONTROL, TYPE_USER_DEFINED, TYPE_UNUSED, TYPE_BYTE = 1, 2, 3, 4, 5, 6
_MATCHED_VERBATIM = {TYPE_CONTROL, TYPE_USER_DEFINED}

_PATTERNS = {
    "gpt2": r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
    "qwen2": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
    "llama3": r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
}
_PRE_ALIASES = {"gpt-2": "gpt2", "gpt2": "gpt2", "default": "gpt2", "qwen2": "qwen2", "llama-bpe": "llama3", "llama3": "llama3"}


class TokenizerError(ValueError):
    """Unusable or unsupported tokenizer metadata, or an un-encodable input."""


@lru_cache(maxsize=1)
def bytes_to_unicode() -> dict[int, str]:
    """The GPT-2 reversible byte -> printable-unicode mapping."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    chars, extra = list(keep), 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


class GgufBpeTokenizer:
    def __init__(
        self,
        tokens: Sequence[str],
        merges: Sequence[str],
        *,
        token_types: Optional[Sequence[int]] = None,
        bos_id: Optional[int] = None,
        eos_id: Optional[int] = None,
        unk_id: Optional[int] = None,
        pre: str = "gpt-2",
    ) -> None:
        if _re is None:
            raise TokenizerError("the 'regex' module is required for Unicode pre-tokenization")
        if not tokens:
            raise TokenizerError("empty vocabulary")
        family = _PRE_ALIASES.get(str(pre).strip().lower())
        if family is None:
            raise TokenizerError(f"unsupported pre-tokenizer {pre!r}; supported: {sorted(_PRE_ALIASES)}")
        self.pre_family = family
        self._pattern = _re.compile(_PATTERNS[family])

        self._tokens = list(tokens)
        if any(not isinstance(t, str) for t in self._tokens):
            raise TokenizerError("tokens must all be strings")
        self._ids: dict[str, int] = {}
        for i, t in enumerate(self._tokens):
            if t in self._ids:
                raise TokenizerError(f"duplicate token {t!r} at ids {self._ids[t]} and {i}")
            self._ids[t] = i
        if token_types is not None and len(token_types) != len(self._tokens):
            raise TokenizerError(f"token_type has {len(token_types)} entries for {len(self._tokens)} tokens")
        self._types = list(token_types) if token_types is not None else [TYPE_NORMAL] * len(self._tokens)

        b2u = bytes_to_unicode()
        self._b2u = b2u
        self._u2b = {u: b for b, u in b2u.items()}
        lacking = [b for b in range(256) if b2u[b] not in self._ids]
        if lacking:
            raise TokenizerError(f"vocabulary lacks {len(lacking)} byte tokens (first: {lacking[:5]}); not lossless byte-level BPE")

        self._rank: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ") if isinstance(m, str) else []
            if len(parts) != 2 or not all(parts):
                raise TokenizerError(f"malformed merge #{rank}: {m!r}")
            left, right = parts
            for piece in (left, right, left + right):
                if piece not in self._ids:
                    raise TokenizerError(f"merge #{rank} {m!r}: {piece!r} is not in the vocabulary")
            self._rank.setdefault((left, right), rank)

        for label, v in (("bos", bos_id), ("eos", eos_id), ("unk", unk_id)):
            if v is not None and not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < len(self._tokens)):
                raise TokenizerError(f"{label} id {v!r} is outside the vocabulary")
        self.bos_id, self.eos_id, self.unk_id = bos_id, eos_id, unk_id

        self._specials = sorted((t for t, i in self._ids.items() if self._types[i] in _MATCHED_VERBATIM and t), key=len, reverse=True)
        self._special_re = _re.compile("(" + "|".join(_re.escape(s) for s in self._specials) + ")") if self._specials else None
        self._cache: dict[str, tuple[int, ...]] = {}

    # ----------------------------------------------------------------- construction
    @classmethod
    def from_metadata(cls, meta: Mapping[str, Any]) -> "GgufBpeTokenizer":
        model = meta.get(KEY_MODEL)
        if model != "gpt2":
            raise TokenizerError(f"{KEY_MODEL}={model!r}: only byte-level BPE ('gpt2') is supported")
        tokens, merges = meta.get(KEY_TOKENS), meta.get(KEY_MERGES)
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise TokenizerError(f"{KEY_TOKENS} missing or empty")
        if not isinstance(merges, (list, tuple)):
            raise TokenizerError(f"{KEY_MERGES} missing (a BPE tokenizer needs merge rules)")
        return cls(
            tokens, merges, token_types=meta.get(KEY_TYPES), bos_id=meta.get(KEY_BOS), eos_id=meta.get(KEY_EOS),
            unk_id=meta.get(KEY_UNK), pre=meta.get(KEY_PRE) or "gpt-2",
        )

    @classmethod
    def from_gguf(cls, source: Any) -> "GgufBpeTokenizer":
        """Build from a GGUF path or an open GgufTensorSource (reads metadata only)."""
        if hasattr(source, "metadata"):
            return cls.from_metadata(source.metadata())
        root = Path(__file__).resolve().parent.parent.parent
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from atlas.sources.gguf_source import GgufTensorSource

        with GgufTensorSource(source) as src:
            return cls.from_metadata(src.metadata())

    # ----------------------------------------------------------------- queries
    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def token_to_id(self, token: str) -> Optional[int]:
        return self._ids.get(token)

    def id_to_token(self, i: int) -> str:
        if not (isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(self._tokens)):
            raise TokenizerError(f"token id {i!r} is outside the vocabulary of {len(self._tokens)}")
        return self._tokens[i]

    def is_special(self, i: int) -> bool:
        return self._types[i] in _MATCHED_VERBATIM if 0 <= i < len(self._types) else False

    # ----------------------------------------------------------------- BPE
    def _bpe(self, word: str) -> tuple[int, ...]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        parts = [self._b2u[b] for b in word.encode("utf-8")]
        rank = self._rank
        while len(parts) > 1:
            best, best_i = None, -1
            for i in range(len(parts) - 1):
                r = rank.get((parts[i], parts[i + 1]))
                if r is not None and (best is None or r < best):
                    best, best_i = r, i
            if best is None:
                break
            parts[best_i:best_i + 2] = [parts[best_i] + parts[best_i + 1]]
        ids = tuple(self._ids[p] for p in parts)
        if len(self._cache) < 50_000:
            self._cache[word] = ids
        return ids

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False, parse_special: bool = True) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a str")
        out: list[int] = []
        if add_bos:
            if self.bos_id is None:
                raise TokenizerError("add_bos requested but the GGUF declares no bos token")
            out.append(self.bos_id)
        chunks: Iterable[str] = self._special_re.split(text) if (parse_special and self._special_re) else [text]
        for chunk in chunks:
            if not chunk:
                continue
            if parse_special and chunk in self._ids and self._types[self._ids[chunk]] in _MATCHED_VERBATIM:
                out.append(self._ids[chunk])
                continue
            for piece in self._pattern.findall(chunk):
                out.extend(self._bpe(piece))
        if add_eos:
            if self.eos_id is None:
                raise TokenizerError("add_eos requested but the GGUF declares no eos token")
            out.append(self.eos_id)
        return out

    def decode(self, ids: Iterable[int], *, skip_special: bool = False) -> str:
        buf = bytearray()
        for i in ids:
            tok = self.id_to_token(i)
            if self._types[i] in _MATCHED_VERBATIM:
                if not skip_special:
                    buf.extend(tok.encode("utf-8"))
                continue
            for ch in tok:
                b = self._u2b.get(ch)
                if b is None:
                    raise TokenizerError(f"token {tok!r} (id {i}) contains a non byte-level character {ch!r}")
                buf.append(b)
        return buf.decode("utf-8", errors="replace")


# ----------------------------------------------------------------------------- self-test


def _gguf_string(s: str) -> bytes:
    r = s.encode("utf-8")
    return len(r).to_bytes(8, "little") + r


def write_tokenizer_gguf(path: Path, kv: dict[str, Any]) -> None:
    """Write a real GGUF v3 file holding only metadata (zero tensors)."""
    import struct

    def val(v: Any) -> bytes:
        if isinstance(v, str):
            return struct.pack("<I", 8) + _gguf_string(v)
        if isinstance(v, bool):
            raise TypeError("bool unsupported in test writer")
        if isinstance(v, int):
            return struct.pack("<I", 4) + struct.pack("<I", v)
        if isinstance(v, list) and v and isinstance(v[0], str):
            return struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(v)) + b"".join(_gguf_string(x) for x in v)
        if isinstance(v, list):
            return struct.pack("<I", 9) + struct.pack("<I", 5) + struct.pack("<Q", len(v)) + b"".join(struct.pack("<i", x) for x in v)
        raise TypeError(type(v))

    body = b"".join(_gguf_string(k) + val(v) for k, v in kv.items())
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(kv)) + body
    head += b"\x00" * ((-len(head)) % 32)
    path.write_bytes(head)


def _reference(kind: str, corpus: list[str], specials: list[str], vocab_size: int):
    """Train a real byte-level BPE with HuggingFace `tokenizers` and return (reference, tokens, merges)."""
    import json

    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    if kind == "gpt2":
        pre = pre_tokenizers.ByteLevel(add_prefix_space=False)
    else:
        pre = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(_PATTERNS[kind]), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
    tok.pre_tokenizer = pre
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=specials, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    spec = json.loads(tok.to_str())
    vocab = spec["model"]["vocab"]
    tokens = [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
    merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
    return tok, tokens, merges


def _selftest() -> int:
    import random
    import tempfile

    failures: list[str] = []

    def check(name: str, cond: bool) -> None:
        print(f"  [{'ok' if cond else 'FAIL'}] {name}")
        if not cond:
            failures.append(name)

    corpus = [
        "The quick brown fox jumps over the lazy dog. It's a lovely day, isn't it? We'll see what they've done.",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n",
        "Numbers: 0 1 2 3 12345 3.14159 2026-12-11 100% $19.99 #hashtag @user_name http://example.com/path?q=1",
        "Café crème brûlée naïve façade Über straße señor ångström",
        "日本語のテキスト 中文文本 한국어 русский текст العربية עברית",
        "Emoji: \U0001F600 \U0001F680 \U0001F44D\U0001F3FD ❤️ and tabs\tand   multiple   spaces\n\n\nnewlines\r\nwindows",
        "<|im_start|>user\nHello there!<|im_end|>\n<|im_start|>assistant\nHi!<|im_end|>",
    ] * 6
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]

    samples = [
        "", " ", "a", "Hello, world!", "The quick brown fox.", "  leading and trailing  ", "tabs\tand\nnewlines\r\n",
        "It's they've we'll I'm you'd don't", "UPPER lower MiXeD", "12345 6789 0 3.14159", "x=1;y=2;print(x+y)",
        "Café naïve Über", "日本語のテキスト", "русский текст",
        "Emoji \U0001F600\U0001F680 \U0001F44D\U0001F3FD end", "a" * 300, "the " * 120, "\n\n\n\n", " \t \n ", "...!!!???",
        "<|im_start|>user\nHi<|im_end|>\n", "text<|endoftext|>more text", "<|im_start|><|im_end|><|endoftext|>",
        "<|not_special|>", "\x00\x01\x02 control \x7f", "é combining", "퟿ edge", "\U0010ffff max",
    ]
    rng = random.Random(87)
    alphabet = list("abcdefghijklmnopqrstuvwxyz ABCXYZ 0123456789 .,;:!?'\"()-_/\\\n\t") + ["é", "ü", "日", "本", "\U0001F600", "❤", "Ж", "  ", "\r\n"]
    for _ in range(250):
        samples.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 60))))

    for kind, pre_key in (("gpt2", "gpt-2"), ("qwen2", "qwen2"), ("llama3", "llama-bpe")):
        ref, tokens, merges = _reference(kind, corpus, specials, vocab_size=700)
        types = [TYPE_CONTROL if t in specials else TYPE_NORMAL for t in tokens]
        eos = tokens.index("<|endoftext|>")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            gguf = Path(t) / "tokenizer-only.gguf"
            write_tokenizer_gguf(gguf, {
                "general.architecture": "llama", KEY_MODEL: "gpt2", KEY_PRE: pre_key, KEY_TOKENS: tokens, KEY_MERGES: merges,
                KEY_TYPES: types, KEY_EOS: eos, KEY_BOS: tokens.index("<|im_start|>"),
            })
            tk = GgufBpeTokenizer.from_gguf(gguf)  # real GGUF file round trip
        check(f"[{kind}] built from a real GGUF file: vocab {tk.vocab_size}, {len(merges)} merges, pre={tk.pre_family}", tk.vocab_size == len(tokens) and tk.pre_family == ("gpt2" if kind == "gpt2" else kind))
        mism = []
        for s in samples:
            want = ref.encode(s).ids
            got = tk.encode(s)
            if got != want:
                mism.append((s[:30], want[:8], got[:8]))
        check(f"[{kind}] encode identical to HF tokenizers reference on {len(samples)} samples", not mism)
        if mism:
            print("     first mismatch:", mism[0])
        dm = [s for s in samples if tk.decode(tk.encode(s)) != s]
        check(f"[{kind}] decode(encode(s)) == s for every sample", not dm)
        dref = [s for s in samples if tk.decode(ref.encode(s).ids) != ref.decode(ref.encode(s).ids, skip_special_tokens=False)]
        check(f"[{kind}] decode identical to reference decode", not dref)

    # --- behaviour details (gpt2 vocab) ---------------------------------------------------
    ref, tokens, merges = _reference("gpt2", corpus, specials, 700)
    types = [TYPE_CONTROL if t in specials else TYPE_NORMAL for t in tokens]
    tk = GgufBpeTokenizer(tokens, merges, token_types=types, bos_id=tokens.index("<|im_start|>"), eos_id=tokens.index("<|endoftext|>"))
    ids = tk.encode("hi<|endoftext|>", add_bos=True, add_eos=True)
    check("special token matched verbatim as ONE id; bos/eos added", ids[0] == tk.bos_id and ids[-1] == tk.eos_id and ids[-2] == tk.eos_id)
    check("parse_special=False encodes special text as plain bytes", tk.eos_id not in tk.encode("<|endoftext|>", parse_special=False) and tk.decode(tk.encode("<|endoftext|>", parse_special=False)) == "<|endoftext|>")
    check("skip_special drops control tokens on decode", tk.decode(tk.encode("a<|im_end|>b"), skip_special=True) == "ab")
    check("encoding is compressive (merges applied)", len(tk.encode("the quick brown fox")) < len("the quick brown fox".encode()))
    check("id_to_token/token_to_id round trip", all(tk.token_to_id(tk.id_to_token(i)) == i for i in range(tk.vocab_size)))

    def raises(fn, exc=TokenizerError) -> bool:
        try:
            fn()
        except exc:
            return True
        return False

    check("out-of-range id rejected on decode", raises(lambda: tk.decode([tk.vocab_size])) and raises(lambda: tk.decode([-1])))
    check("add_bos without bos id rejected", raises(lambda: GgufBpeTokenizer(tokens, merges).encode("x", add_bos=True)))
    check("non-str input rejected", raises(lambda: tk.encode(5), TypeError))  # type: ignore[arg-type]
    check("SPM/llama tokenizer model refused, not guessed", raises(lambda: GgufBpeTokenizer.from_metadata({KEY_MODEL: "llama", KEY_TOKENS: ["a"], KEY_MERGES: []})))
    check("missing merges refused", raises(lambda: GgufBpeTokenizer.from_metadata({KEY_MODEL: "gpt2", KEY_TOKENS: tokens})))
    check("missing tokens refused", raises(lambda: GgufBpeTokenizer.from_metadata({KEY_MODEL: "gpt2", KEY_MERGES: merges})))
    check("unknown pre-tokenizer refused", raises(lambda: GgufBpeTokenizer(tokens, merges, pre="mystery")))
    check("vocab lacking byte tokens refused (not lossless)", raises(lambda: GgufBpeTokenizer(tokens[:100], [])))
    check("duplicate token refused", raises(lambda: GgufBpeTokenizer(tokens + [tokens[5]], merges)))
    check("merge referencing unknown piece refused", raises(lambda: GgufBpeTokenizer(tokens, merges + ["zzzq qqqz"])))
    check("malformed merge refused", raises(lambda: GgufBpeTokenizer(tokens, merges + ["nospace"])))
    check("token_type length mismatch refused", raises(lambda: GgufBpeTokenizer(tokens, merges, token_types=[1, 2])))
    check("bos id out of range refused", raises(lambda: GgufBpeTokenizer(tokens, merges, bos_id=10**6)))

    # --- real golden GGUF has no tokenizer -> clear refusal, not a fake tokenizer ------------------------------
    gold = Path(__file__).resolve().parents[2] / "fixtures" / "golden_llama_tiny" / "model_f32.gguf"
    if gold.is_file():
        try:
            GgufBpeTokenizer.from_gguf(gold)
            check("golden fixture without tokenizer metadata is refused", False)
        except TokenizerError as exc:
            check("golden fixture without tokenizer metadata is refused", KEY_MODEL in str(exc))
    else:
        check("golden fixture present", False)

    if failures:
        print(f"ATLAS-087 FAIL: {failures}")
        return 1
    print("ATLAS-087 PASS")
    return 0


def main() -> int:
    return _selftest()


if __name__ == "__main__":
    sys.exit(main())
