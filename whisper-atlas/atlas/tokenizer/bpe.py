"""Byte-level BPE ``TokenizerAdapter`` for Whisper ATLAS (ATLAS-086).

``BpeTokenizer`` implements ``atlas.interfaces.TokenizerAdapter`` for GPT-2
style byte-level BPE vocabularies (the kind GGUF files embed as
``tokenizer.ggml.tokens`` + ``tokenizer.ggml.merges``): exact ``encode`` /
``decode``, optional BOS/EOS, and special tokens matched in text.

Two interchangeable backends produce the same ids:

``tokenizers``  HuggingFace ``tokenizers`` (Rust), used when importable.
``pure``        a dependency-free Python implementation: GPT-2 byte<->unicode
                table, a hand-written GPT-2 pre-tokenizer (``unicodedata``,
                no ``regex`` module), and the standard lowest-rank-pair-first
                BPE merge loop with a per-word cache.

``backend="auto"`` (default) prefers ``tokenizers`` and silently falls back to
``pure``; ``"tokenizers"`` raises if the library is missing; ``"pure"`` forces
the fallback. ``backend_name`` reports which one is live.

Scope, stated plainly: the pre-tokenizer is the GPT-2 pattern
(``'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+``).
Llama-3/Qwen2 use different split patterns and are not handled here; asking
for one raises ``TokenizerError`` instead of tokenizing subtly wrong.

Strictness
    The vocabulary must contain all 256 byte-level characters, so any text
    encodes with no unknown token. Merges must be well-formed ``"left right"``
    pairs. BOS/EOS and every special token must exist in the vocabulary. Text
    that is not valid Unicode (a lone surrogate) and token ids outside the
    vocabulary raise ``TokenizerError`` rather than being silently altered.
"""

from __future__ import annotations

import sys
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import atlas  # noqa: F401
except ImportError:  # run as a script: python atlas/tokenizer/bpe.py
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent.parent))

from atlas.errors import AtlasError  # noqa: E402
from atlas.interfaces import TokenizerAdapter  # noqa: E402

PRETOKENIZERS = ("gpt2",)


class TokenizerError(AtlasError):
    """Bad vocabulary, bad merges, bad text, or an id outside the vocabulary."""

    def __init__(self, message: str, cause: Optional[str] = None) -> None:
        super().__init__(code="TOKENIZER", subsystem="TOKENIZER", message=message, cause=cause)


# --- GPT-2 byte <-> unicode table -------------------------------------------

def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2's reversible byte -> printable-character map (every byte, no spaces/controls)."""
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    mapping, extra = {}, 0
    for b in range(256):
        if b in keep:
            mapping[b] = chr(b)
        else:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


BYTE_TO_CHAR: Dict[int, str] = _bytes_to_unicode()
CHAR_TO_BYTE: Dict[str, int] = {c: b for b, c in BYTE_TO_CHAR.items()}


# --- GPT-2 pre-tokenizer (no `regex` dependency) ------------------------------

# Unicode White_Space, which is what the regex \s means in the reference engine
# (Python's str.isspace() is wider: it also accepts U+001C..U+001F).
_WHITESPACE = frozenset(
    list(range(0x09, 0x0E)) + [0x20, 0x85, 0xA0, 0x1680] + list(range(0x2000, 0x200B))
    + [0x2028, 0x2029, 0x202F, 0x205F, 0x3000]
)
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


def _is_space(ch: str) -> bool:
    return ord(ch) in _WHITESPACE


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "L"


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch)[0] == "N"


def _is_other(ch: str) -> bool:  # [^\s\p{L}\p{N}]
    return not _is_space(ch) and not _is_letter(ch) and not _is_number(ch)


def gpt2_split(text: str) -> List[str]:
    """Split ``text`` exactly as the GPT-2 pre-tokenizer pattern does.

    Alternatives are tried in the pattern's order at each position:
    contractions, `` ?\\p{L}+``, `` ?\\p{N}+``, `` ?[^\\s\\p{L}\\p{N}]+``,
    ``\\s+(?!\\S)`` (a whitespace run, minus its last char when a non-space
    follows, so that char can lead the next word), then ``\\s+``.
    """
    out: List[str] = []
    n, i = len(text), 0
    while i < n:
        ch = text[i]
        if ch == "'":
            hit = next((c for c in _CONTRACTIONS if text.startswith(c, i)), None)
            if hit:
                out.append(hit)
                i += len(hit)
                continue
        for test in (_is_letter, _is_number, _is_other):
            j = i + 1 if ch == " " else i  # optional single leading space
            if j < n and test(text[j]):
                k = j
                while k < n and test(text[k]):
                    k += 1
                out.append(text[i:k])
                i = k
                break
        else:
            # whitespace run (the character here is whitespace, or a lone space before one)
            j = i
            while j < n and _is_space(text[j]):
                j += 1
            if j < n and j - i > 1:
                j -= 1  # \s+(?!\S): leave the last space to lead the next token
            out.append(text[i:j])
            i = j
    return out


# --- the tokenizer -----------------------------------------------------------

class BpeTokenizer(TokenizerAdapter):
    """Exact byte-level BPE with BOS/EOS handling and special tokens."""

    def __init__(
        self,
        vocab: Mapping[str, int],
        merges: Sequence[Any],
        *,
        bos_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        special_tokens: Iterable[str] = (),
        add_bos: bool = False,
        add_eos: bool = False,
        backend: str = "auto",
        pretokenizer: str = "gpt2",
    ) -> None:
        if pretokenizer not in PRETOKENIZERS:
            raise TokenizerError("unsupported pre-tokenizer", cause=f"{pretokenizer!r}; supported: {list(PRETOKENIZERS)}")
        if backend not in ("auto", "tokenizers", "pure"):
            raise TokenizerError("unknown backend", cause=f"{backend!r}; use auto, tokenizers or pure")

        self._vocab = self._check_vocab(vocab)
        self._id_to_token = {i: t for t, i in self._vocab.items()}
        self._merge_pairs = self._check_merges(merges, self._vocab)
        self._ranks = {pair: rank for rank, pair in enumerate(self._merge_pairs)}

        self._bos = self._check_id("bos_token_id", bos_token_id)
        self._eos = self._check_id("eos_token_id", eos_token_id)
        names = list(dict.fromkeys(special_tokens))
        for tid in (self._bos, self._eos):
            if tid is not None and self._id_to_token[tid] not in names:
                names.append(self._id_to_token[tid])  # BOS/EOS are always special
        for name in names:
            if not isinstance(name, str) or not name:
                raise TokenizerError("special tokens must be non-empty strings", cause=repr(name))
            if name not in self._vocab:
                raise TokenizerError("special token is not in the vocabulary", cause=repr(name))
        self._specials: Dict[str, int] = {name: self._vocab[name] for name in names}
        self._special_ids = frozenset(self._specials.values())
        self._special_order = sorted(self._specials, key=lambda s: (-len(s), s))  # longest first
        self.add_bos, self.add_eos = bool(add_bos), bool(add_eos)

        self._cache: Dict[str, List[int]] = {}
        self._hf_special = self._hf_plain = None
        self._backend = self._select_backend(backend)

    # -- construction helpers ------------------------------------------------
    @classmethod
    def from_tokenizer_metadata(cls, meta: Any, *, special_tokens: Iterable[str] = (), **kwargs: Any) -> "BpeTokenizer":
        """Build from ``atlas.sources.gguf_source.TokenizerMetadata`` (ATLAS-048).

        The GGUF vocabulary is the ``tokens`` array (index == id) and the BPE
        rules are ``merges``; BOS/EOS come from the file's ids.
        """
        if not getattr(meta, "present", False) or meta.tokens is None:
            raise TokenizerError("source carries no embedded tokenizer vocabulary")
        if meta.merges is None:
            raise TokenizerError("source carries no BPE merges (tokenizer.ggml.merges)")
        vocab = {tok: i for i, tok in enumerate(meta.tokens)}
        if len(vocab) != len(meta.tokens):
            raise TokenizerError("embedded vocabulary has duplicate tokens")
        return cls(vocab, meta.merges, bos_token_id=meta.bos_token_id, eos_token_id=meta.eos_token_id,
                   special_tokens=special_tokens, **kwargs)

    @staticmethod
    def _check_vocab(vocab: Mapping[str, int]) -> Dict[str, int]:
        if not isinstance(vocab, Mapping) or not vocab:
            raise TokenizerError("vocab must be a non-empty mapping of token -> id")
        out: Dict[str, int] = {}
        seen = set()
        for token, tid in vocab.items():
            if not isinstance(token, str) or isinstance(tid, bool) or not isinstance(tid, int) or tid < 0:
                raise TokenizerError("vocab entries must be str -> non-negative int", cause=f"{token!r}: {tid!r}")
            if tid in seen:
                raise TokenizerError("two tokens share one id", cause=f"id {tid}")
            seen.add(tid)
            out[token] = tid
        missing = [b for b in range(256) if BYTE_TO_CHAR[b] not in out]
        if missing:
            raise TokenizerError(
                "vocabulary lacks byte-level characters, so some text could not be encoded",
                cause=f"{len(missing)} of 256 missing, first byte {missing[0]}")
        return out

    @staticmethod
    def _check_merges(merges: Sequence[Any], vocab: Mapping[str, int]) -> List[Tuple[str, str]]:
        pairs: List[Tuple[str, str]] = []
        for index, item in enumerate(merges):
            if isinstance(item, str):
                parts = item.split(" ")
            elif isinstance(item, (tuple, list)):
                parts = list(item)
            else:
                raise TokenizerError("merge must be 'left right' or a pair", cause=f"merges[{index}]={item!r}")
            if len(parts) != 2 or not all(isinstance(p, str) and p for p in parts):
                raise TokenizerError("merge must have exactly two non-empty parts", cause=f"merges[{index}]={item!r}")
            if parts[0] + parts[1] not in vocab:
                raise TokenizerError("merge result is not in the vocabulary", cause=f"merges[{index}]={item!r}")
            pairs.append((parts[0], parts[1]))
        return pairs

    def _check_id(self, label: str, tid: Optional[int]) -> Optional[int]:
        if tid is None:
            return None
        if isinstance(tid, bool) or not isinstance(tid, int):
            raise TokenizerError(f"{label} must be an integer", cause=repr(tid))
        if tid not in self._id_to_token:
            raise TokenizerError(f"{label} is not in the vocabulary", cause=str(tid))
        return tid

    def _select_backend(self, backend: str) -> str:
        if backend == "pure":
            return "pure"
        try:
            from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
        except ImportError as exc:
            if backend == "tokenizers":
                raise TokenizerError("the 'tokenizers' package is not installed", cause=str(exc)) from exc
            return "pure"

        def build(with_specials: bool) -> Any:
            tk = Tokenizer(models.BPE(vocab=dict(self._vocab), merges=list(self._merge_pairs)))
            tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
            tk.decoder = decoders.ByteLevel()
            if with_specials and self._specials:
                tk.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in self._special_order])
            return tk

        self._hf_special, self._hf_plain = build(True), build(False)
        return "tokenizers"

    # -- properties ------------------------------------------------------------
    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    @property
    def special_tokens(self) -> Dict[str, int]:
        return dict(self._specials)

    def bos_token_id(self) -> Optional[int]:
        return self._bos

    def eos_token_id(self) -> Optional[int]:
        return self._eos

    def token_to_id(self, token: str) -> Optional[int]:
        return self._vocab.get(token)

    def id_to_token(self, token_id: int) -> Optional[str]:
        return self._id_to_token.get(token_id)

    # -- encode ----------------------------------------------------------------
    def encode(self, text: str, *, add_bos: Optional[bool] = None, add_eos: Optional[bool] = None,
               parse_special: bool = True) -> List[int]:
        """Token ids for ``text``.

        ``add_bos`` / ``add_eos`` override the constructor defaults. With
        ``parse_special=True`` special-token strings in the text become their
        single ids; with False they are tokenized as ordinary text.
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        try:
            text.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise TokenizerError("text is not valid Unicode (lone surrogate)", cause=str(exc)) from exc
        want_bos = self.add_bos if add_bos is None else add_bos
        want_eos = self.add_eos if add_eos is None else add_eos
        if want_bos and self._bos is None:
            raise TokenizerError("add_bos requested but no bos_token_id is configured")
        if want_eos and self._eos is None:
            raise TokenizerError("add_eos requested but no eos_token_id is configured")

        ids: List[int] = [self._bos] if want_bos else []  # type: ignore[list-item]
        if text:
            if self._backend == "tokenizers":
                hf = self._hf_special if (parse_special and self._specials) else self._hf_plain
                ids.extend(hf.encode(text, add_special_tokens=False).ids)
            else:
                ids.extend(self._encode_pure(text, parse_special))
        if want_eos:
            ids.append(self._eos)  # type: ignore[arg-type]
        return ids

    def _encode_pure(self, text: str, parse_special: bool) -> List[int]:
        ids: List[int] = []
        for kind, chunk in self._split_specials(text) if (parse_special and self._specials) else [("text", text)]:
            if kind == "special":
                ids.append(self._specials[chunk])
                continue
            for piece in gpt2_split(chunk):
                ids.extend(self._encode_piece(piece))
        return ids

    def _split_specials(self, text: str) -> List[Tuple[str, str]]:
        """Leftmost-longest special-token matches; everything else is plain text."""
        out: List[Tuple[str, str]] = []
        n, i, start = len(text), 0, 0
        first_chars = {s[0] for s in self._special_order}
        while i < n:
            if text[i] in first_chars:
                hit = next((s for s in self._special_order if text.startswith(s, i)), None)
                if hit is not None:
                    if start < i:
                        out.append(("text", text[start:i]))
                    out.append(("special", hit))
                    i += len(hit)
                    start = i
                    continue
            i += 1
        if start < n:
            out.append(("text", text[start:]))
        return out

    def _encode_piece(self, piece: str) -> List[int]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        mapped = "".join(BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
        ids = [self._vocab[tok] for tok in self._merge_word(mapped)]
        if len(self._cache) < 50_000:
            self._cache[piece] = ids
        return ids

    def _merge_word(self, word: str) -> List[str]:
        parts = list(word)
        while len(parts) > 1:
            best, best_rank = None, len(self._ranks)
            for k in range(len(parts) - 1):
                rank = self._ranks.get((parts[k], parts[k + 1]))
                if rank is not None and rank < best_rank:
                    best, best_rank = (parts[k], parts[k + 1]), rank
            if best is None:
                break
            merged: List[str] = []
            k = 0
            while k < len(parts):
                if k < len(parts) - 1 and parts[k] == best[0] and parts[k + 1] == best[1]:
                    merged.append(best[0] + best[1])
                    k += 2
                else:
                    merged.append(parts[k])
                    k += 1
            parts = merged
        return parts

    # -- decode ----------------------------------------------------------------
    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        """Text for ``token_ids`` (special tokens are kept unless ``skip_special``).

        Invalid UTF-8 produced by a token sequence that cuts a character is
        replaced with U+FFFD, like the reference decoder.
        """
        chunks: List[str] = []
        run = bytearray()
        for tid in token_ids:
            if isinstance(tid, bool) or not isinstance(tid, int):
                raise TokenizerError("token ids must be integers", cause=repr(tid))
            token = self._id_to_token.get(tid)
            if token is None:
                raise TokenizerError("token id is not in the vocabulary", cause=str(tid))
            if tid in self._special_ids:
                if run:
                    chunks.append(bytes(run).decode("utf-8", errors="replace"))
                    run.clear()
                if not skip_special:
                    chunks.append(token)
                continue
            for ch in token:
                run.append(CHAR_TO_BYTE[ch])
        if run:
            chunks.append(bytes(run).decode("utf-8", errors="replace"))
        return "".join(chunks)


def main() -> int:
    """Self-check on a tiny hand-built vocabulary (needs neither a model nor ``tokenizers``)."""
    vocab = {BYTE_TO_CHAR[b]: b for b in range(256)}
    merges = ["h e", "l l", "he ll", "hell o"]
    for left, right in (("h", "e"), ("l", "l"), ("he", "ll"), ("hell", "o")):
        vocab[left + right] = len(vocab)
    vocab["<s>"] = len(vocab)
    vocab["</s>"] = len(vocab)
    tok = BpeTokenizer(vocab, merges, bos_token_id=vocab["<s>"], eos_token_id=vocab["</s>"], backend="pure")
    hello = vocab["hello"]
    ids = tok.encode("hello", add_bos=True, add_eos=True)
    checks = [
        ("merges collapse 'hello' to one token", tok.encode("hello") == [hello]),
        ("BOS/EOS wrap the ids", ids == [vocab["<s>"], hello, vocab["</s>"]]),
        ("special token in text is one id", tok.encode("a</s>b")[1] == vocab["</s>"]),
        ("roundtrip incl. unicode", tok.decode(tok.encode("héllo \U0001f600\n")) == "héllo \U0001f600\n"),
        ("skip_special drops BOS/EOS", tok.decode(ids, skip_special=True) == "hello"),
        ("GPT-2 split keeps leading spaces", gpt2_split("I don't  go") == ["I", " don", "'t", " ", " go"]),
    ]
    try:
        hf = BpeTokenizer(vocab, merges, bos_token_id=vocab["<s>"], eos_token_id=vocab["</s>"], backend="tokenizers")
        checks.append(("tokenizers backend agrees with pure", hf.encode("hello a</s>b", add_bos=True) == tok.encode("hello a</s>b", add_bos=True)))
    except TokenizerError:
        print("  note: 'tokenizers' not installed; pure backend only")
    for name, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if not all(ok for _, ok in checks):
        print("ATLAS086_BPE_FAIL")
        return 1
    print(f"ATLAS086_BPE_OK {len(checks)}/{len(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
