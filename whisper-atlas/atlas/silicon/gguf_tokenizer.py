"""Native tokenizer selection from GGUF metadata (BPE, SentencePiece, WordPiece).

This module reads only the GGUF metadata section. BPE and SentencePiece use
ATLAS's production tokenizer implementations; BERT-style WordPiece uses a
greedy longest-match engine over the embedded token table. No model weights,
network assets, or llama.cpp process are needed.
"""
from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any, Sequence

from atlas.sources.gguf_source import GgufTensorSource
from atlas.tokenizer.gguf_bpe import GgufBpe
from atlas.tokenizer.gguf_spm import GGUFSPMTokenizer

TOKEN_KEY = "tokenizer.ggml.tokens"
MODEL_KEY = "tokenizer.ggml.model"
WORDPIECE_MODELS = frozenset({"bert", "wordpiece", "word_piece"})


class GgufTokenizerError(ValueError):
    """Invalid or unsupported tokenizer metadata embedded in a GGUF file."""


def _token_id(value: Any, *, label: str, vocab_size: int) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < vocab_size:
        raise GgufTokenizerError(f"{label}={value!r} is outside vocabulary size {vocab_size}")
    return value


def _read_metadata(path: str | Path) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_file() or model_path.suffix.lower() != ".gguf":
        raise GgufTokenizerError(f"expected an existing .gguf file, got {model_path}")
    try:
        with GgufTensorSource(model_path) as source:
            metadata = source.metadata()
    except Exception as exc:
        raise GgufTokenizerError(f"cannot read GGUF metadata from {model_path}: {exc}") from exc
    tokens = metadata.get(TOKEN_KEY)
    if not isinstance(tokens, (list, tuple)) or not tokens:
        raise GgufTokenizerError(f"{TOKEN_KEY} is missing or empty")
    if any(not isinstance(token, str) for token in tokens):
        raise GgufTokenizerError(f"{TOKEN_KEY} must contain only strings")
    return metadata


class WordPieceTokenizer:
    """Greedy longest-match tokenizer for GGUF BERT/WordPiece vocabularies."""

    def __init__(
        self,
        tokens: Sequence[str],
        *,
        unk_id: int,
        lowercase: bool = True,
        strip_accents: bool | None = None,
        max_input_chars_per_word: int = 100,
        token_types: Sequence[int] | None = None,
        bos_id: int | None = None,
        eos_id: int | None = None,
    ) -> None:
        if not tokens or any(not isinstance(token, str) for token in tokens):
            raise GgufTokenizerError("WordPiece vocabulary must be a non-empty string array")
        if len(set(tokens)) != len(tokens):
            raise GgufTokenizerError("WordPiece vocabulary contains duplicate tokens")
        if token_types is not None and len(token_types) != len(tokens):
            raise GgufTokenizerError("token_type array length does not match vocabulary")
        if type(max_input_chars_per_word) is not int or max_input_chars_per_word < 1:
            raise GgufTokenizerError("max_input_chars_per_word must be a positive integer")
        self.tokens = list(tokens)
        self.id_of = {token: index for index, token in enumerate(self.tokens)}
        self.unk_id = _token_id(unk_id, label="unknown_token_id", vocab_size=len(tokens))
        assert self.unk_id is not None
        self.bos_id = _token_id(bos_id, label="bos_token_id", vocab_size=len(tokens))
        self.eos_id = _token_id(eos_id, label="eos_token_id", vocab_size=len(tokens))
        self.lowercase = bool(lowercase)
        self.strip_accents = self.lowercase if strip_accents is None else bool(strip_accents)
        self.max_input_chars_per_word = max_input_chars_per_word
        self.token_types = list(token_types) if token_types is not None else [1] * len(tokens)
        self._special_ids = {
            index for index, kind in enumerate(self.token_types) if kind in (2, 3, 4, 5)
        }
        if bos_id is not None:
            self._special_ids.add(bos_id)
        if eos_id is not None:
            self._special_ids.add(eos_id)
        if self.tokens[self.unk_id] not in ("[UNK]", "<unk>"):
            # Metadata's explicit unknown ID is authoritative; this branch is
            # intentionally informational and does not reject model vocabularies.
            pass

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any]) -> "WordPieceTokenizer":
        tokens = metadata.get(TOKEN_KEY)
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise GgufTokenizerError(f"{TOKEN_KEY} is missing or empty")
        unk_id = metadata.get("tokenizer.ggml.unknown_token_id")
        if unk_id is None:
            unk_id = next((i for i, token in enumerate(tokens) if token in ("[UNK]", "<unk>")), None)
        if unk_id is None:
            raise GgufTokenizerError("WordPiece metadata has no unknown_token_id or [UNK] token")
        lowercase = metadata.get("tokenizer.ggml.lowercase", True)
        strip_accents = metadata.get("tokenizer.ggml.strip_accents")
        try:
            return cls(
                tokens,
                unk_id=unk_id,
                lowercase=lowercase,
                strip_accents=strip_accents,
                max_input_chars_per_word=metadata.get("tokenizer.ggml.max_input_chars_per_word", 100),
                token_types=metadata.get("tokenizer.ggml.token_type"),
                bos_id=metadata.get("tokenizer.ggml.bos_token_id"),
                eos_id=metadata.get("tokenizer.ggml.eos_token_id"),
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, GgufTokenizerError):
                raise
            raise GgufTokenizerError(f"invalid WordPiece metadata: {exc}") from exc

    def _normalize(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("encode expects a string")
        if self.lowercase:
            text = text.lower()
        if self.strip_accents:
            text = "".join(
                char for char in unicodedata.normalize("NFD", text)
                if unicodedata.category(char) != "Mn"
            )
        return text

    @staticmethod
    def _is_punctuation(char: str) -> bool:
        if len(char) != 1:
            return False
        code = ord(char)
        if (33 <= code <= 47) or (58 <= code <= 64) or (91 <= code <= 96) or (123 <= code <= 126):
            return True
        return unicodedata.category(char).startswith("P")

    @staticmethod
    def _is_cjk(char: str) -> bool:
        code = ord(char)
        return (
            0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F
            or 0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF
            or 0xF900 <= code <= 0xFAFF or 0x2F800 <= code <= 0x2FA1F
        )

    def _basic_tokens(self, text: str) -> list[str]:
        text = self._normalize(text)
        out: list[str] = []
        word: list[str] = []

        def flush() -> None:
            if word:
                out.append("".join(word))
                word.clear()

        for char in text:
            category = unicodedata.category(char)
            if char in ("\x00", "\ufffd") or (category.startswith("C") and char not in "\t\n\r"):
                continue
            if char.isspace():
                flush()
            elif self._is_cjk(char):
                flush()
                out.append(char)
            elif self._is_punctuation(char):
                flush()
                out.append(char)
            else:
                word.append(char)
        flush()
        return out

    def _wordpiece(self, word: str) -> list[int]:
        if len(word) > self.max_input_chars_per_word:
            return [self.unk_id]
        pieces: list[int] = []
        start = 0
        while start < len(word):
            end = len(word)
            matched: int | None = None
            while start < end:
                text = word[start:end] if start == 0 else "##" + word[start:end]
                matched = self.id_of.get(text)
                if matched is not None:
                    break
                end -= 1
            if matched is None:
                return [self.unk_id]
            pieces.append(matched)
            start = end
        return pieces

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        if not isinstance(text, str):
            raise TypeError("encode expects a string")
        specials = sorted(
            ((self.tokens[index], index) for index in self._special_ids if self.tokens[index]),
            key=lambda item: len(item[0]), reverse=True,
        )
        cursor = 0
        while cursor < len(text):
            found_at, found_token, found_id = len(text), "", -1
            for token, token_id in specials:
                at = text.find(token, cursor)
                if at >= 0 and at < found_at:
                    found_at, found_token, found_id = at, token, token_id
            end = found_at if found_id >= 0 else len(text)
            for piece in self._basic_tokens(text[cursor:end]):
                ids.extend(self._wordpiece(piece))
            if found_id < 0:
                break
            ids.append(found_id)
            cursor = found_at + len(found_token)
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        pieces: list[str] = []
        for raw_id in token_ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or not 0 <= raw_id < len(self.tokens):
                raise GgufTokenizerError(f"token id {raw_id!r} is outside vocabulary size {len(self.tokens)}")
            if raw_id in self._special_ids:
                if not skip_special:
                    pieces.append(self.tokens[raw_id])
                continue
            token = self.tokens[raw_id]
            if token.startswith("##"):
                if pieces:
                    pieces[-1] += token[2:]
                else:
                    pieces.append(token[2:])
            elif self._is_punctuation(token) and pieces:
                pieces[-1] += token
            else:
                pieces.append(token)
        return " ".join(pieces)


class GgufTokenizer:
    """Metadata-backed adapter with ``encode`` / ``decode`` / ``vocab_size``."""

    def __init__(self, path: str | Path, metadata: dict[str, Any]) -> None:
        self.path = Path(path)
        self.model = str(metadata.get(MODEL_KEY, "")).strip().lower()
        self.tokens = list(metadata[TOKEN_KEY])
        self.bos_id = _token_id(metadata.get("tokenizer.ggml.bos_token_id"), label="bos_token_id", vocab_size=len(self.tokens))
        self.eos_id = _token_id(metadata.get("tokenizer.ggml.eos_token_id"), label="eos_token_id", vocab_size=len(self.tokens))
        self._add_bos = bool(metadata.get("tokenizer.ggml.add_bos_token", False))
        self._add_eos = bool(metadata.get("tokenizer.ggml.add_eos_token", False))

        if self.model in WORDPIECE_MODELS:
            self.kind = "wordpiece"
            self._backend = WordPieceTokenizer.from_metadata(metadata)
        elif "tokenizer.ggml.merges" in metadata:
            self.kind = "bpe"
            try:
                self._backend = GgufBpe(self.tokens, metadata.get("tokenizer.ggml.merges") or [])
            except (KeyError, TypeError, ValueError) as exc:
                raise GgufTokenizerError(f"cannot initialize GGUF BPE tokenizer: {exc}") from exc
        elif metadata.get("tokenizer.ggml.scores") is not None:
            self.kind = "sentencepiece"
            try:
                self._backend = GGUFSPMTokenizer(
                    self.tokens,
                    metadata["tokenizer.ggml.scores"],
                    metadata.get("tokenizer.ggml.token_type"),
                    bos_id=self.bos_id,
                    eos_id=self.eos_id,
                    unk_id=metadata.get("tokenizer.ggml.unknown_token_id"),
                    byte_fallback=bool(metadata.get("tokenizer.ggml.byte_fallback", False)),
                )
            except (TypeError, ValueError) as exc:
                raise GgufTokenizerError(f"cannot initialize GGUF SentencePiece tokenizer: {exc}") from exc
        else:
            raise GgufTokenizerError(
                f"unsupported GGUF tokenizer model {self.model!r}: expected BPE merges, SentencePiece scores, or WordPiece"
            )

    @classmethod
    def from_gguf(cls, path: str | Path) -> "GgufTokenizer":
        metadata = _read_metadata(path)
        return cls(path, metadata)

    @classmethod
    def from_metadata(cls, metadata: dict[str, Any], *, label: str = "<metadata>") -> "GgufTokenizer":
        tokens = metadata.get(TOKEN_KEY)
        if not isinstance(tokens, (list, tuple)) or not tokens:
            raise GgufTokenizerError(f"{TOKEN_KEY} is missing or empty")
        return cls(label, metadata)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def encode(self, text: str, *, add_bos: bool | None = None, add_eos: bool | None = None) -> list[int]:
        ids = list(self._backend.encode(text))
        bos = self._add_bos if add_bos is None else bool(add_bos)
        eos = self._add_eos if add_eos is None else bool(add_eos)
        if bos:
            if self.bos_id is None:
                raise GgufTokenizerError("BOS requested but GGUF declares no bos_token_id")
            if not ids or ids[0] != self.bos_id:
                ids.insert(0, self.bos_id)
        if eos:
            if self.eos_id is None:
                raise GgufTokenizerError("EOS requested but GGUF declares no eos_token_id")
            if not ids or ids[-1] != self.eos_id:
                ids.append(self.eos_id)
        return ids

    def decode(self, token_ids: Sequence[int], *, skip_special: bool = False) -> str:
        if self.kind == "wordpiece":
            return self._backend.decode(token_ids, skip_special=skip_special)
        if self.kind == "sentencepiece":
            return self._backend.decode(token_ids, include_specials=not skip_special)
        return self._backend.decode(token_ids)


def load_gguf_tokenizer(path: str | Path) -> GgufTokenizer:
    """Load tokenizer metadata directly from a GGUF file."""
    return GgufTokenizer.from_gguf(path)


def main() -> int:
    import pytest

    test_file = Path(__file__).resolve().parents[2] / "tests" / "silicon" / "test_silicon_087_tokenizer.py"
    result = pytest.main([str(test_file), "-q", "-s", "-p", "no:cacheprovider"])
    if result == pytest.ExitCode.OK:
        print("SILICON_087_GGUF_TOKENIZER_PASS")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
