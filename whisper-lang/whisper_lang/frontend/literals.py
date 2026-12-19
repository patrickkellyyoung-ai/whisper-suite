"""Tokenize Whisper numeric, bool, null, string, and interpolation literals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LiteralError(Exception):
    def __init__(self, message: str, index: int) -> None:
        super().__init__(f"{message} at {index}")
        self.message = message
        self.index = index


@dataclass(frozen=True)
class Token:
    kind: str
    value: Any
    lexeme: str
    start: int


_ESCAPES = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "{": "{",
    "}": "}",
}


def _is_ident(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _read_string(src: str, start: int) -> tuple[Token, int]:
    i = start + 1
    segments: list[dict[str, str]] = []
    text: list[str] = []
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == '"':
            if text:
                segments.append({"text": "".join(text)})
            kind = "interp" if any("expr" in part for part in segments) else "string"
            value: Any = segments if kind == "interp" else "".join(part["text"] for part in segments)
            return Token(kind, value, src[start:i + 1], start), i + 1
        if ch == "\\":
            if i + 1 >= n:
                raise LiteralError("truncated escape", i)
            nxt = src[i + 1]
            if nxt == "u":
                hex_digits = src[i + 2:i + 6]
                if len(hex_digits) < 4 or any(c not in "0123456789abcdefABCDEF" for c in hex_digits):
                    raise LiteralError("bad unicode escape", i)
                text.append(chr(int(hex_digits, 16)))
                i += 6
                continue
            if nxt not in _ESCAPES:
                raise LiteralError("bad escape", i)
            text.append(_ESCAPES[nxt])
            i += 2
            continue
        if ch == "{":
            if text:
                segments.append({"text": "".join(text)})
                text = []
            end = src.find("}", i + 1)
            if end < 0:
                raise LiteralError("unterminated interpolation", i)
            expr = src[i + 1:end].strip()
            if not expr or not all(_is_ident(c) or c in ". " for c in expr):
                raise LiteralError("bad interpolation", i)
            segments.append({"expr": expr})
            i = end + 1
            continue
        if ch == "\n":
            raise LiteralError("unterminated string", start)
        text.append(ch)
        i += 1
    raise LiteralError("unterminated string", start)


def _read_number(src: str, start: int) -> tuple[Token, int]:
    i = start
    body = src[start:]
    if body.startswith(("0x", "0X", "0b", "0B")):
        prefix = body[:2].lower()
        digits = body[2:]
        alphabet = "0123456789abcdefABCDEF" if prefix == "0x" else "01"
        j = 0
        while j < len(digits) and digits[j] in alphabet:
            j += 1
        if j == 0 or (j < len(digits) and (digits[j].isalnum() or digits[j] == "_")):
            raise LiteralError("malformed integer", start)
        lexeme = body[:2 + j]
        base = 16 if prefix == "0x" else 2
        return Token("int", int(lexeme[2:], base), lexeme, start), start + len(lexeme)
    j = start
    saw_dot = False
    saw_exp = False
    while j < len(src):
        ch = src[j]
        if ch.isdigit():
            j += 1
            continue
        if ch == "." and not saw_dot and not saw_exp:
            if j + 1 >= len(src) or not src[j + 1].isdigit():
                break
            saw_dot = True
            j += 1
            continue
        if ch in "eE" and not saw_exp and j > start:
            saw_exp = True
            j += 1
            if j < len(src) and src[j] in "+-":
                j += 1
            if j >= len(src) or not src[j].isdigit():
                raise LiteralError("malformed float", start)
            continue
        break
    lexeme = src[start:j]
    if not lexeme or not lexeme[0].isdigit():
        raise LiteralError("malformed number", start)
    if saw_dot or saw_exp:
        return Token("float", float(lexeme), lexeme, start), j
    return Token("int", int(lexeme), lexeme, start), j


def tokenize(src: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    keywords = {"true": True, "false": False, "null": None}
    while i < len(src):
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch == '"':
            token, i = _read_string(src, i)
            tokens.append(token)
            continue
        if ch.isdigit():
            token, i = _read_number(src, i)
            tokens.append(token)
            continue
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < len(src) and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            if word not in keywords:
                raise LiteralError("unknown literal", i)
            kind = "null" if word == "null" else "bool"
            tokens.append(Token(kind, keywords[word], word, i))
            i = j
            continue
        raise LiteralError("unknown literal", i)
    return tokens
