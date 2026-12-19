"""Native SentencePiece Unigram tokenizer with Viterbi segmentation (ATLAS3-082).

Text is normalised the SentencePiece way: spaces become the meta symbol
U+2581 (``▁``) and a leading ``▁`` is added, so word starts are marked.

Segmentation is Viterbi over character positions. For every end position the
best score is the maximum over pieces that end there of
``best[start] + score(piece)``. Backtracking gives the highest-scoring
segmentation. A character with no covering piece falls back to its UTF-8
bytes (``<0xNN>`` pieces) when the vocabulary has them, and to ``<unk>``
otherwise. Byte fallback keeps every input encodable and round-trippable.

Scope: Unigram only. BPE merges and the GGUF tokenizer loader are separate
tickets; a vocabulary is given here as ``[(piece, score), ...]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

SPACE = "▁"
UNK = "<unk>"


class TokenizerError(ValueError):
    """Raised for an invalid vocabulary or input."""


def byte_piece(b: int) -> str:
    return f"<0x{b:02X}>"


@dataclass(frozen=True)
class Encoding:
    ids: list[int]
    pieces: list[str]
    score: float


class UnigramTokenizer:
    def __init__(self, vocab: Sequence[tuple[str, float]], unk_score: float = -1e4):
        if not vocab:
            raise TokenizerError("vocabulary must not be empty")
        self.pieces: list[str] = []
        self.scores: list[float] = []
        self.index: dict[str, int] = {}
        for piece, score in vocab:
            if piece in self.index:
                raise TokenizerError(f"duplicate piece {piece!r}")
            if not math.isfinite(score):
                raise TokenizerError(f"non-finite score for {piece!r}")
            self.index[piece] = len(self.pieces)
            self.pieces.append(piece)
            self.scores.append(float(score))
        if UNK not in self.index:
            self.index[UNK] = len(self.pieces)
            self.pieces.append(UNK)
            self.scores.append(float(unk_score))
        self.unk_id = self.index[UNK]
        self.byte_ids = {b: self.index[byte_piece(b)] for b in range(256)
                         if byte_piece(b) in self.index}
        self.max_len = max(len(p) for p in self.pieces if p != UNK)

    @staticmethod
    def normalize(text: str) -> str:
        if text == "":
            return ""
        return SPACE + text.replace(" ", SPACE)

    def encode(self, text: str) -> Encoding:
        norm = self.normalize(text)
        n = len(norm)
        neg = -math.inf
        best = [neg] * (n + 1)
        back: list[tuple[int, int] | None] = [None] * (n + 1)
        best[0] = 0.0
        for end in range(1, n + 1):
            lo = max(0, end - self.max_len)
            for start in range(lo, end):
                if best[start] == neg:
                    continue
                piece = norm[start:end]
                pid = self.index.get(piece)
                if pid is not None and piece != UNK:
                    cand = best[start] + self.scores[pid]
                    if cand > best[end]:
                        best[end] = cand
                        back[end] = (start, pid)
            if best[end] == neg:
                # No piece covers this character: byte fallback, else unk.
                start = end - 1
                if best[start] == neg:
                    continue
                ch = norm[start:end]
                data = ch.encode("utf-8")
                if self.byte_ids and all(b in self.byte_ids for b in data):
                    # Byte pieces cost the unk score per byte so they stay a last resort.
                    cand = best[start] + self.scores[self.unk_id] * len(data)
                    best[end] = cand
                    back[end] = (start, -1)
                else:
                    best[end] = best[start] + self.scores[self.unk_id]
                    back[end] = (start, self.unk_id)
        if n and best[n] == neg:
            raise TokenizerError("no segmentation found")
        ids: list[int] = []
        pieces: list[str] = []
        pos = n
        while pos > 0:
            start, pid = back[pos]
            if pid == -1:
                chunk = norm[start:pos].encode("utf-8")
                for b in reversed(chunk):
                    ids.append(self.byte_ids[b])
                    pieces.append(byte_piece(b))
            else:
                ids.append(pid)
                pieces.append(self.pieces[pid])
            pos = start
        ids.reverse()
        pieces.reverse()
        return Encoding(ids=ids, pieces=pieces, score=best[n] if n else 0.0)

    def decode(self, ids: Sequence[int]) -> str:
        out = bytearray()
        for i in ids:
            if i < 0 or i >= len(self.pieces):
                raise TokenizerError(f"id {i} out of range")
            piece = self.pieces[i]
            if piece == UNK:
                out += "⁇".encode("utf-8")   # visible marker for unknown
            elif piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                out.append(int(piece[3:5], 16))
            else:
                out += piece.encode("utf-8")
        text = out.decode("utf-8", errors="replace")
        text = text.replace(SPACE, " ")
        return text[1:] if text.startswith(" ") else text
