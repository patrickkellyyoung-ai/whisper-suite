"""ATLAS-422: Unified tokenizer factory — HF local dir OR GGUF embedded, streaming.

``load_tokenizer(model_path)`` auto-selects a tokenizer backend for a model path:

* a model *directory* holding ``tokenizer.json`` (a HuggingFace local dir,
  e.g. beside a Safetensors model)  ->  byte-level BPE (:class:`BpeTokenizer`)
* a standalone ``*.gguf`` file whose header embeds ``tokenizer.ggml.*``:
    - with ``tokenizer.ggml.merges``            ->  BPE (:class:`GgufBpe`)
    - otherwise (SentencePiece/Unigram scores)  ->  :class:`GGUFSPMTokenizer`

Every backend is wrapped in :class:`UniversalTokenizer`, which satisfies the
core :class:`~atlas.interfaces.TokenizerAdapter` contract (encode / decode /
eos_token_id) and adds a true streaming UTF-8 incremental decoder built on
:class:`~atlas.tokenizer.stream_decode.StreamDecoder`: a multi-byte code point
split across byte-fallback tokens is never surfaced as U+FFFD until all of its
bytes have arrived, and complete UTF-8 prefixes stream out immediately.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Optional, Sequence

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from atlas.interfaces import TokenizerAdapter
from atlas.tokenizer.bpe import BpeTokenizer, BYTE_TO_CHAR
from atlas.tokenizer.gguf_bpe import GgufBpe, _piece_bytes as _gguf_bpe_piece_bytes
from atlas.tokenizer.gguf_spm import GGUFSPMTokenizer, SPACE, TYPE_BYTE
from atlas.tokenizer.stream_decode import StreamDecoder
from atlas.sources.gguf_source import GgufTensorSource

PASS_TOKEN = "ATLAS_422_UNIVERSAL_TOKENIZER_OK"

_KIND_HF = "hf_bpe"
_KIND_GGUF_BPE = "gguf_bpe"
_KIND_GGUF_SPM = "gguf_spm"

# GPT-2 byte -> printable-char table is bijective; invert it to map each
# byte-level token string back to its raw bytes for streaming decode.
_CHAR_TO_BYTE: Mapping[str, int] = {ch: byte for byte, ch in BYTE_TO_CHAR.items()}


class UniversalTokenizeError(ValueError):
    """Raised when no supported tokenizer can be resolved for a model path."""


def _token_bytes(token: str) -> bytes:
    """Recover the raw bytes of a byte-level BPE token string.

    Byte-level tokens are sequences of GPT-2 printable byte characters; the
    inverse lookups reproduce the original bytes so the stream decoder can
    reassemble real UTF-8.  Characters outside the byte table (should not occur
    for a well-formed byte-level BPE) fall back to their ordinal byte.
    """
    out = bytearray()
    for ch in token:
        b = _CHAR_TO_BYTE.get(ch)
        out.append(b if b is not None else ord(ch) & 0xFF)
    return bytes(out)


class UniversalTokenizer(TokenizerAdapter):
    """Unified tokenizer: an HF / GGUF-BPE / GGUF-SPM backend plus streaming decode."""

    def __init__(
        self,
        backend,
        *,
        kind: str,
        tokens: Sequence[str],
        eos_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = None,
        token_types: Optional[Sequence[int]] = None,
        label: str = "",
    ) -> None:
        self._backend = backend
        self.kind = kind
        self.label = label
        self._eos = eos_token_id
        self._bos = bos_token_id
        self._tokens = list(tokens)
        self._tok_types = list(token_types) if token_types is not None else None
        if not self._tokens:
            raise UniversalTokenizeError(f"{label}: empty token vocabulary")

    # -- TokenizerAdapter contract ---------------------------------------------------
    def encode(self, text: str) -> list[int]:
        return self._backend.encode(text)

    def decode(self, token_ids: Sequence[int]) -> str:
        return self._backend.decode(list(token_ids))

    def eos_token_id(self) -> Optional[int]:
        return self._eos

    def bos_token_id(self) -> Optional[int]:
        return self._bos

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def id_to_token(self, token_id: int) -> str:
        if not (0 <= int(token_id) < len(self._tokens)):
            raise UniversalTokenizeError(
                f"{self.label}: token id out of range: {token_id}")
        return self._tokens[int(token_id)]

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (f"<UniversalTokenizer kind={self.kind} vocab={self.vocab_size} "
                f"label={self.label!r}>")

    # -- streaming UTF-8 incremental decode ------------------------------------------
    def stream(self, token_ids: Sequence[int]) -> Iterator[str]:
        """Yield decoded text incrementally; never emits U+FFFD for a half byte sequence."""
        decoder = StreamDecoder()
        for tid in token_ids:
            if self.kind == _KIND_GGUF_SPM:
                piece = self._tokens[int(tid)]
                typed_byte = self._tok_types is not None and int(tid) < len(self._tok_types) \
                    and self._tok_types[int(tid)] == TYPE_BYTE
                if typed_byte:
                    text = decoder.push_token(piece)          # "<0xHH>" -> one byte
                else:
                    # Ordinary SentencePiece pieces use ▁ for spaces.
                    text = decoder.push_token(piece.replace(SPACE, " "))
                if text:
                    yield text
            elif self.kind == _KIND_GGUF_BPE:
                # GGUF-BPE vocab uses "<0xHH>" byte tokens and any merged pieces
                # (plain text); recover the raw bytes of each token.
                blob = _gguf_bpe_piece_bytes(self._tokens[int(tid)])
                text = decoder.push_bytes(blob)
                if text:
                    yield text
            else:
                blob = _token_bytes(self._tokens[int(tid)])
                text = decoder.push_bytes(blob)
                if text:
                    yield text
        tail = decoder.flush()
        if tail:
            yield tail

    def stream_all(self, token_ids: Sequence[int]) -> str:
        return "".join(self.stream(token_ids))


def _hf_tokens_from_vocab(vocab: Mapping[str, int]) -> list[str]:
    tokens: list[str] = [""] * len(vocab)
    for tok, tid in vocab.items():
        tokens[tid] = tok
    if any(not t for t in tokens):
        raise UniversalTokenizeError("tokenizer.json vocab ids are not dense 0..N-1")
    return tokens


def _load_hf(model_path: Path) -> UniversalTokenizer:
    tj = model_path / "tokenizer.json"
    if not tj.is_file():
        raise UniversalTokenizeError(f"{model_path}: no tokenizer.json (HF local tokenizer)")
    try:
        data = json.loads(tj.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise UniversalTokenizeError(f"{tj}: unreadable tokenizer.json ({exc})") from exc
    model = data.get("model") or {}
    if model.get("type") != "BPE":
        raise UniversalTokenizeError(
            f"{tj}: tokenizer.json model.type={model.get('type')!r} is not BPE")
    vocab = model.get("vocab") or {}
    if not isinstance(vocab, dict) or not vocab:
        raise UniversalTokenizeError(f"{tj}: BPE model has no vocab")
    merges = model.get("merges") or []
    eos = bos = None
    specials: list[str] = []
    if isinstance(data.get("added_tokens"), list):
        for at in data["added_tokens"]:
            tok = at.get("content")
            if not tok:
                continue
            specials.append(tok)
            if tok in ("<s>", "<bos>", "<BOS>", "<|begin_of_text|>"):
                bos = at.get("id")
            elif tok in ("</s>", "<eos>", "<EOS>"):
                eos = at.get("id")
    backend = BpeTokenizer(vocab, merges, eos_token_id=eos, bos_token_id=bos,
                           special_tokens=[t for t in specials if t in vocab])
    tokens = _hf_tokens_from_vocab(vocab)
    return UniversalTokenizer(
        backend, kind=_KIND_HF, tokens=tokens, eos_token_id=eos, bos_token_id=bos,
        label=f"hf:{tj}")


def _load_gguf(path: Path) -> UniversalTokenizer:
    src = GgufTensorSource(path)
    try:
        meta = src.metadata()
    finally:
        src.close()
    tokens = meta.get("tokenizer.ggml.tokens")
    if not tokens:
        raise UniversalTokenizeError(f"{path.name}: GGUF embeds no tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    bos = meta.get("tokenizer.ggml.bos_token_id")
    eos = meta.get("tokenizer.ggml.eos_token_id")
    if merges:
        backend = GgufBpe(tokens=list(tokens), merges=list(merges))
        return UniversalTokenizer(
            backend, kind=_KIND_GGUF_BPE, tokens=list(tokens),
            eos_token_id=eos, bos_token_id=bos, label=f"gguf_bpe:{path.name}")
    spm = GGUFSPMTokenizer.from_gguf(path)
    return UniversalTokenizer(
        spm, kind=_KIND_GGUF_SPM, tokens=list(tokens), token_types=spm.token_types,
        eos_token_id=eos, bos_token_id=bos, label=f"gguf_spm:{path.name}")


def load_tokenizer(model_path) -> UniversalTokenizer:
    """Auto-select an HF-local-dir, GGUF-BPE, or GGUF-SPM tokenizer for ``model_path``."""
    path = Path(model_path)
    if path.is_dir():
        return _load_hf(path)
    if path.is_file() and path.suffix.lower() == ".gguf":
        return _load_gguf(path)
    if path.is_file():
        # A bare tokenizer.json given directly: treat its directory as the HF dir.
        return _load_hf(path.parent)
    raise UniversalTokenizeError(f"no such model path: {model_path}")


def _self_test() -> None:
    # Stream a multi-byte codepoint one byte at a time via byte-fallback tokens.
    dec = StreamDecoder()
    emitted = ""
    for byte in "☀".encode("utf-8"):
        emitted += dec.push_token(f"<0x{byte:02X}>")
    assert emitted == "☀" and dec.pending == b""

    # Wrap a tiny byte-level BPE and confirm streaming round-trips exactly.
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2}
    base = 3
    for b in range(256):
        vocab[BYTE_TO_CHAR[b]] = base + b
    backend = BpeTokenizer(vocab, merges=[], eos_token_id=2, bos_token_id=1,
                           special_tokens=["<unk>", "<s>", "</s>"])
    tok = UniversalTokenizer(backend, kind=_KIND_HF, tokens=_hf_tokens_from_vocab(vocab),
                             eos_token_id=2, bos_token_id=1, label="selftest")
    text = "hi 👋"
    ids = tok.encode(text)
    assert tok.decode(ids) == text
    assert tok.stream_all(ids) == text
    assert "\ufffd" not in tok.stream_all(ids)
    print(PASS_TOKEN)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _self_test()
        return 0
    if len(args) == 1:
        print(load_tokenizer(args[0]))
        return 0
    raise SystemExit("universal.py [model_path] — no args runs the self-test")


if __name__ == "__main__":
    raise SystemExit(main())