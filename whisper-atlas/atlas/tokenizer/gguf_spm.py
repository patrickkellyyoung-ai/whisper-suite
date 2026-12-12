"""ATLAS-420: GGUF embedded SentencePiece/Unigram tokenizer (Gemma/Mistral).

Builds a Viterbi/Unigram tokenizer from GGUF ``tokenizer.ggml.tokens`` /
``scores`` / ``token_type`` arrays. Encoding normalizes spaces to ``▁``
(U+2581, SentencePiece convention, with dummy prefix), then runs the
classic unigram DP maximizing total piece score. Characters not covered
by any piece fall back to byte tokens (``<0xXX>``) when present in the
vocab (``byte_fallback``), else the unknown token — so any text encodes,
and ``decode(encode(text)) == text`` exactly for arbitrary unicode.

Decoding concatenates pieces, maps ``▁`` back to space, reassembles byte
tokens into UTF-8, and skips control/unused specials unless requested.
``from_gguf(path)`` parses the tokenizer arrays straight from a GGUF
header (streaming KV parse, no tensor data read).
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Mapping, Sequence

SPACE = "\u2581"  # ▁

# GGUF tokenizer token_type values (gguf-py): NORMAL=1 UNKNOWN=2 CONTROL=3
# USER_DEFINED=4 UNUSED=5 BYTE=6
TYPE_NORMAL, TYPE_UNKNOWN, TYPE_CONTROL, TYPE_BYTE = 1, 2, 3, 6


class SPMTokenizerError(ValueError):
    pass


def _byte_piece(byte: int) -> str:
    return f"<0x{byte:02X}>"


class GGUFSPMTokenizer:
    def __init__(self, tokens: Sequence[str], scores: Sequence[float],
                 token_types: Sequence[int] | None = None, *,
                 bos_id: int | None = None, eos_id: int | None = None,
                 unk_id: int | None = None, byte_fallback: bool = False,
                 add_bos: bool = False, add_eos: bool = False):
        if len(tokens) != len(scores):
            raise SPMTokenizerError(f"tokens/scores length mismatch: {len(tokens)} vs {len(scores)}")
        self.tokens = list(tokens)
        self.scores = [float(s) for s in scores]
        self.token_types = (list(token_types) if token_types is not None
                            else [TYPE_NORMAL] * len(tokens))
        if len(self.token_types) != len(tokens):
            raise SPMTokenizerError("token_types length mismatch")
        self.bos_id, self.eos_id = bos_id, eos_id
        self.unk_id = unk_id if unk_id is not None else self._find_type(TYPE_UNKNOWN)
        self.byte_fallback = bool(byte_fallback)
        self.add_bos, self.add_eos = bool(add_bos), bool(add_eos)
        self._id_of = {t: i for i, t in enumerate(self.tokens)}
        self._byte_id = {}
        if self.byte_fallback:
            for b in range(256):
                pid = self._id_of.get(_byte_piece(b))
                if pid is not None:
                    self._byte_id[b] = pid
        self._max_piece = max((len(t) for t in self.tokens), default=0)

    def _find_type(self, ttype: int):
        for i, t in enumerate(self.token_types):
            if t == ttype:
                return i
        return None

    @classmethod
    def from_vocab(cls, tokens, scores, token_types=None, **kw) -> "GGUFSPMTokenizer":
        return cls(tokens, scores, token_types, **kw)

    @classmethod
    def from_gguf(cls, path: str | Path) -> "GGUFSPMTokenizer":
        meta = _read_gguf_tokenizer_kv(Path(path))
        tokens = meta.get("tokenizer.ggml.tokens")
        scores = meta.get("tokenizer.ggml.scores")
        if not tokens or scores is None:
            raise SPMTokenizerError(
                f"{path}: no tokenizer.ggml.tokens/scores arrays in GGUF header "
                "(tokenizer may be BPE or absent)")
        types = meta.get("tokenizer.ggml.token_type")
        return cls(
            tokens, scores, types,
            bos_id=meta.get("tokenizer.ggml.bos_token_id"),
            eos_id=meta.get("tokenizer.ggml.eos_token_id"),
            unk_id=meta.get("tokenizer.ggml.unknown_token_id"),
            byte_fallback=bool(meta.get("tokenizer.ggml.byte_fallback", False)),
            add_bos=bool(meta.get("tokenizer.ggml.add_bos_token", False)),
            add_eos=bool(meta.get("tokenizer.ggml.add_eos_token", False)),
        )

    # -- encode (Viterbi) -------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError(f"text must be str, got {type(text).__name__}")
        s = SPACE + text.replace(" ", SPACE) if text else ""
        n = len(s)
        neg = float("-inf")
        best = [neg] * (n + 1)
        back: list[tuple[int, list[int]]] = [(0, [])] * (n + 1)
        best[0] = 0.0
        for i in range(n):
            if best[i] == neg:
                continue
            advanced = False
            upper = min(n, i + self._max_piece)
            for j in range(i + 1, upper + 1):
                pid = self._id_of.get(s[i:j])
                if pid is None:
                    continue
                # Byte pieces are single-purpose fallbacks, not Viterbi pieces.
                if self.token_types[pid] == TYPE_BYTE:
                    continue
                cand = best[i] + self.scores[pid]
                if cand > best[j]:
                    best[j] = cand
                    back[j] = (i, [pid])
                    advanced = True
            # Byte fallback: consume one character as its UTF-8 byte tokens.
            if self.byte_fallback:
                raw = s[i].encode("utf-8")
                if all(b in self._byte_id for b in raw):
                    cand = best[i] + sum(self.scores[self._byte_id[b]] for b in raw)
                    if cand > best[i + 1]:
                        best[i + 1] = cand
                        back[i + 1] = (i, [self._byte_id[b] for b in raw])
                        advanced = True
            if not advanced and self.unk_id is not None:
                cand = best[i] - 20.0
                if cand > best[i + 1]:
                    best[i + 1] = cand
                    back[i + 1] = (i, [self.unk_id])
            elif not advanced and not self.byte_fallback:
                # No covering piece and no fallback: fail loudly rather than
                # silently dropping the character.
                if self.unk_id is None:
                    raise SPMTokenizerError(
                        f"no piece covers character {s[i]!r} at {i} and no unk/byte fallback")
        ids: list[int] = []
        pos = n
        while pos > 0:
            prev, chunk = back[pos]
            if pos == prev:  # unreachable safety
                raise SPMTokenizerError("Viterbi backtrack failed")
            ids = chunk + ids
            pos = prev
        out: list[int] = []
        if self.add_bos and self.bos_id is not None:
            out.append(self.bos_id)
        out.extend(ids)
        if self.add_eos and self.eos_id is not None:
            out.append(self.eos_id)
        return out

    # -- decode -------------------------------------------------------------------
    def decode(self, ids: Sequence[int], *, include_specials: bool = False) -> str:
        pieces: list[str] = []
        buf = bytearray()

        def flush():
            if buf:
                pieces.append(bytes(buf).decode("utf-8", errors="replace"))
                buf.clear()

        for pid in ids:
            if not (0 <= int(pid) < len(self.tokens)):
                raise SPMTokenizerError(f"token id out of range: {pid}")
            ttype = self.token_types[int(pid)]
            piece = self.tokens[int(pid)]
            if ttype == TYPE_BYTE:
                buf.append(int(piece[3:5], 16))
                continue
            flush()
            if ttype in (TYPE_CONTROL, 5) and not include_specials:  # CONTROL / UNUSED
                continue
            if ttype == TYPE_UNKNOWN and not include_specials:
                pieces.append("\ufffd")
                continue
            pieces.append(piece)
        flush()
        text = "".join(pieces).replace(SPACE, " ")
        # Drop the dummy-prefix space: exactly one leading space at the first
        # non-special piece (specials like <s> may precede it when included).
        if not include_specials:
            return text[1:] if text.startswith(" ") else text
        # With specials included, remove the dummy space after any leading
        # special tokens instead of at the very start of the string.
        for marker in ("<s>", "[BOS]"):
            if text.startswith(marker + " "):
                return marker + text[len(marker) + 1:]
        return text[1:] if text.startswith(" ") else text


# --- GGUF header KV reader (tokenizer arrays only; stops before tensors) -------

_KV_FMT = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
           4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 10: ("<Q", 8),
           11: ("<q", 8), 12: ("<e", 2)}


def _read_gguf_tokenizer_kv(path: Path) -> dict:
    data = path.read_bytes()
    if data[:4] != b"GGUF":
        raise SPMTokenizerError(f"{path}: bad magic, not a GGUF file")
    off = 4
    (version,) = struct.unpack_from("<I", data, off); off += 4
    if version != 3:
        raise SPMTokenizerError(f"{path}: unsupported GGUF version {version}")
    (tensor_count, kv_count) = struct.unpack_from("<QQ", data, off); off += 16

    def read_str(o):
        (n,) = struct.unpack_from("<Q", data, o)
        o += 8
        return data[o:o + n].decode("utf-8"), o + n

    meta: dict = {}
    for _ in range(kv_count):
        key, off = read_str(off)
        (ktype,) = struct.unpack_from("<I", data, off); off += 4
        if ktype == 8:
            value, off = read_str(off)
        elif ktype == 7:  # bool
            value = bool(data[off]); off += 1
        elif ktype == 9:  # array
            (etype,) = struct.unpack_from("<I", data, off); off += 4
            (count,) = struct.unpack_from("<Q", data, off); off += 8
            if etype == 8:
                value = []
                for _ in range(count):
                    item, off = read_str(off)
                    value.append(item)
            elif etype in _KV_FMT:
                fmt, size = _KV_FMT[etype]
                value = [struct.unpack_from(fmt, data, off + i * size)[0]
                         for i in range(count)]
                off += size * count
            else:
                raise SPMTokenizerError(f"unsupported GGUF array element type {etype}")
        elif ktype in _KV_FMT:
            fmt, size = _KV_FMT[ktype]
            (value,) = struct.unpack_from(fmt, data, off)
            off += size
        else:
            raise SPMTokenizerError(f"unsupported GGUF KV type {ktype} for {key}")
        meta[key] = value
    return meta
