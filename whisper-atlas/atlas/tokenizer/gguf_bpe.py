"""BPE tokenizer loaded from GGUF KV metadata (ATLAS-419).

``tokenizer.ggml.tokens`` is the vocabulary. ``tokenizer.ggml.merges`` is a
list of ``"left right"`` pairs, earliest first. Byte tokens use the
``<0xHH>`` form. A merge is applied only when the vocabulary contains a
token whose bytes equal the two pieces joined together.
"""
from __future__ import annotations

import re
import sys
from typing import Iterable, Optional, Sequence

_BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_BYTE_PART = re.compile(r"<0x([0-9A-Fa-f]{2})>")
_SPECIAL = re.compile(r"<\|[^|]+?\|>")


class BpeError(ValueError):
    pass


def _piece_bytes(token: str) -> bytes:
    match = _BYTE.match(token)
    if match:
        return bytes([int(match.group(1), 16)])
    parts = _BYTE_PART.findall(token)
    rebuilt = "".join(f"<0x{part.upper()}>" for part in parts)
    if parts and rebuilt.upper() == token.upper():
        return bytes(int(part, 16) for part in parts)
    return token.encode("utf-8")


class GgufBpe:
    def __init__(self, tokens: Sequence[str], merges: Sequence[str] = ()) -> None:
        if not tokens:
            raise BpeError("token vocabulary is empty")
        self.tokens = [str(tok) for tok in tokens]
        self.id_of: dict[str, int] = {}
        self.by_bytes: dict[bytes, str] = {}
        for index, token in enumerate(self.tokens):
            if token in self.id_of:
                raise BpeError(f"duplicate token {token!r}")
            self.id_of[token] = index
            blob = _piece_bytes(token)
            # Prefer a real string over a later alias of the same bytes.
            self.by_bytes.setdefault(blob, token)
        self.rank: dict[tuple[str, str], int] = {}
        for index, merge in enumerate(merges):
            parts = str(merge).split(" ")
            if len(parts) != 2 or not parts[0] or not parts[1]:
                raise BpeError(f"merge must be 'left right', got {merge!r}")
            pair = (parts[0], parts[1])
            if pair not in self.rank:
                self.rank[pair] = index

    @classmethod
    def from_metadata(cls, kv: dict) -> "GgufBpe":
        try:
            tokens = kv["tokenizer.ggml.tokens"]
        except KeyError as exc:
            raise BpeError("tokenizer.ggml.tokens is required") from exc
        merges = kv.get("tokenizer.ggml.merges") or []
        return cls(tokens, merges)

    def decode(self, ids: Iterable[int]) -> str:
        chunks = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id < 0 or token_id >= len(self.tokens):
                raise BpeError(f"token id {token_id} is outside the vocabulary")
            chunks.append(_piece_bytes(self.tokens[token_id]))
        return b"".join(chunks).decode("utf-8")

    def _special_spans(self, text: str) -> list[tuple[str, bool]]:
        """Split text into specials that exist in the vocab and plain spans."""
        spans: list[tuple[str, bool]] = []
        cursor = 0
        for match in _SPECIAL.finditer(text):
            token = match.group(0)
            if token not in self.id_of:
                continue
            if match.start() > cursor:
                spans.append((text[cursor:match.start()], False))
            spans.append((token, True))
            cursor = match.end()
        if cursor < len(text):
            spans.append((text[cursor:], False))
        return spans or [("", False)]

    def _merge(self, symbols: list[str]) -> list[str]:
        while len(symbols) >= 2:
            best_index = -1
            best_rank = len(self.rank) + 1
            for index in range(len(symbols) - 1):
                rank = self.rank.get((symbols[index], symbols[index + 1]))
                if rank is None or rank >= best_rank:
                    continue
                left, right = symbols[index], symbols[index + 1]
                if (left + right) not in self.id_of:
                    joined = _piece_bytes(left) + _piece_bytes(right)
                    if joined not in self.by_bytes:
                        continue
                best_rank = rank
                best_index = index
            if best_index < 0:
                break
            left, right = symbols[best_index], symbols[best_index + 1]
            if (left + right) in self.id_of:
                merged = left + right
            else:
                merged = self.by_bytes[_piece_bytes(left) + _piece_bytes(right)]
            symbols = symbols[:best_index] + [merged] + symbols[best_index + 2:]
        return symbols

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise BpeError("encode expects a string")
        ids: list[int] = []
        for span, is_special in self._special_spans(text):
            if span == "" and not is_special:
                continue
            if is_special:
                ids.append(self.id_of[span])
                continue
            symbols = []
            for byte in span.encode("utf-8"):
                token = f"<0x{byte:02X}>"
                if token not in self.id_of:
                    raise BpeError(f"vocabulary is missing byte token {token}")
                symbols.append(token)
            for token in self._merge(symbols):
                ids.append(self.id_of[token])
        return ids


def _tiny_vocab() -> GgufBpe:
    tokens = [f"<0x{i:02X}>" for i in range(256)]
    extras = ["he", "hel", "hell", "hello", "de", "def", "é", "😀", "<|eot_id|>"]
    tokens.extend(extras)
    merges = [
        "<0x68> <0x65>",          # he
        "he <0x6C>",              # hel
        "hel <0x6C>",             # hell
        "hell <0x6F>",            # hello
        "<0x64> <0x65>",          # de
        "de <0x66>",              # def
        "<0xC3> <0xA9>",          # é
        "<0xF0> <0x9F>",
        "<0xF0><0x9F> <0x98>",
    ]
    # The emoji merges need the intermediate tokens in the vocabulary.
    tokens.extend(["<0xF0><0x9F>", "<0xF0><0x9F><0x98>"])
    merges.append("<0xF0><0x9F><0x98> <0x80>")
    return GgufBpe(tokens, merges)


def _self_test() -> None:
    tok = _tiny_vocab()
    samples = [
        "hello",
        "def f():\n    return 1",
        "héllo 😀",
        "hello<|eot_id|>!",
    ]
    for text in samples:
        ids = tok.encode(text)
        assert tok.decode(ids) == text, text
    hello = tok.encode("hello")
    assert tok.tokens[hello[0]] == "hello"
    assert hello == [tok.id_of["hello"]]
    special = tok.encode("hello<|eot_id|>")
    assert special[-1] == tok.id_of["<|eot_id|>"]
    loaded = GgufBpe.from_metadata({
        "tokenizer.ggml.tokens": tok.tokens,
        "tokenizer.ggml.merges": [
            "<0x68> <0x65>",
            "he <0x6C>",
            "hel <0x6C>",
            "hell <0x6F>",
            "<0x64> <0x65>",
            "de <0x66>",
            "<0xC3> <0xA9>",
            "<0xF0> <0x9F>",
            "<0xF0><0x9F> <0x98>",
            "<0xF0><0x9F><0x98> <0x80>",
        ],
    })
    assert loaded.decode(loaded.encode("hello")) == "hello"
    try:
        GgufBpe(["a"], ["not-a-pair"])
        raise AssertionError("bad merge must fail")
    except BpeError:
        pass
    print("ATLAS_419_OK")


def main(argv: Optional[Sequence[str]] = None) -> int:
    if argv is None and len(sys.argv) == 1:
        _self_test()
        return 0
    raise SystemExit("gguf_bpe.py runs its self-test with no arguments")


if __name__ == "__main__":
    raise SystemExit(main())
