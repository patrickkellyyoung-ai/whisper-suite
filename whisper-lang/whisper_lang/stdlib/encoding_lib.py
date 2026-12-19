"""Whisper stdlib: ``std.base64`` Base64 / Base32 / Hex / URL codecs (WHISP-309).

All codecs are written from RFC 4648 (Base16/32/32hex/64/64url) and RFC 3986 (percent-encoding) and return a ``Result``
(``whisper_lang.vm.values``): ``Result(True, value)`` or ``Result(False, Map{code, message, index})`` where ``index`` is
the 0-based offset of the first offending character (``-1`` when not applicable).  Nothing raises for bad input.

*Inputs* may be ``Str`` (UTF-8), ``List`` of ``Int`` 0..255 (a Whisper byte array) or Python bytes-like objects.
*Decoders* return ``Str`` when the bytes are valid UTF-8 and ``binary=False`` (default), otherwise (``binary=True``) a
``List`` of ``Int``; invalid UTF-8 without ``binary=True`` is an error (``enc_not_utf8``), never silently replaced.

Decoding is strict: characters outside the alphabet, misplaced or wrong-length padding, data after padding, impossible
lengths and non-canonical trailing bits (``"QR=="``) are errors.  ``padding="optional"`` accepts either spelling and
``ignore_whitespace=True`` skips CR/LF/space/tab (MIME style).
"""
from __future__ import annotations

from typing import Any, Optional

from whisper_lang.vm.values import Int, List, Map, Result, Str, wmap

__all__ = ["base64_encode", "base64_decode", "base32_encode", "base32_decode", "hex_encode", "hex_decode", "url_encode",
           "url_decode", "to_byte_list", "ok", "err"]

_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_B64URL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
_B32 = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567"
_B32HEX = "0123456789ABCDEFGHIJKLMNOPQRSTUV"
_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_HEXDIGITS = "0123456789abcdefABCDEF"
_WS = " \t\r\n"


def ok(value: Any) -> Result:
    return Result(True, value)


def err(code: str, message: str, index: int = -1) -> Result:
    return Result(False, wmap([(Str("code"), Str(code)), (Str("message"), Str(message)), (Str("index"), Int(index))]))


class _Fail(Exception):
    def __init__(self, code: str, message: str, index: int = -1) -> None:
        super().__init__(message)
        self.code, self.message, self.index = code, message, index

    def result(self) -> Result:
        return err(self.code, self.message, self.index)


def _bytes_in(data: Any) -> bytes:
    if isinstance(data, Str):
        return data.text.encode("utf-8", errors="strict")
    if isinstance(data, str):
        return data.encode("utf-8", errors="strict")
    if isinstance(data, (bytes, bytearray, memoryview)):
        return bytes(data)
    if isinstance(data, List):
        out = bytearray()
        for i, item in enumerate(data.items):
            if not isinstance(item, Int) or not 0 <= item.n <= 255:
                raise _Fail("enc_bad_type", f"byte list element {i} must be an Int 0..255", i)
            out.append(item.n)
        return bytes(out)
    raise _Fail("enc_bad_type", f"expected Str, byte List or bytes, got {type(data).__name__}")


def to_byte_list(data: bytes) -> List:
    """Python bytes -> Whisper byte array (``List`` of ``Int``)."""
    return List(tuple(Int(b) for b in data))


def _bytes_out(raw: bytes, binary: bool) -> Any:
    if binary:
        return to_byte_list(raw)
    try:
        return Str(raw.decode("utf-8", errors="strict"))
    except UnicodeDecodeError as exc:
        raise _Fail("enc_not_utf8", f"decoded bytes are not valid UTF-8 (at byte {exc.start}); use binary=True", exc.start)


def _text_in(text: Any) -> str:
    if isinstance(text, Str):
        return text.text
    if isinstance(text, str):
        return text
    raise _Fail("enc_bad_type", f"encoded text must be Str, got {type(text).__name__}")


# ====================================================================== generic base-2^k codec (Base32 / Base64)
def _encode(raw: bytes, alphabet: str, bits: int, quantum_chars: int, pad: bool) -> str:
    out: list = []
    acc = nbits = 0
    for byte in raw:
        acc = (acc << 8) | byte
        nbits += 8
        while nbits >= bits:
            nbits -= bits
            out.append(alphabet[(acc >> nbits) & ((1 << bits) - 1)])
        acc &= (1 << nbits) - 1
    if nbits:
        out.append(alphabet[(acc << (bits - nbits)) & ((1 << bits) - 1)])
    if pad:
        out.extend("=" * (-len(out) % quantum_chars))
    return "".join(out)


def _decode(text: str, alphabet: str, bits: int, quantum_chars: int, padding: str, ignore_ws: bool, kind: str) -> bytes:
    if padding not in ("require", "forbid", "optional"):
        raise _Fail("enc_bad_option", "padding must be 'require', 'forbid' or 'optional'")
    index = {c: i for i, c in enumerate(alphabet)}
    chars: list = []
    pad_from = -1
    for pos, ch in enumerate(text):
        if ignore_ws and ch in _WS:
            continue
        if ch == "=":
            if pad_from < 0:
                pad_from = pos
            continue
        if pad_from >= 0:
            raise _Fail("enc_data_after_padding", f"data after padding at index {pos}", pos)
        if ch not in index:
            raise _Fail("enc_bad_char", f"{ch!r} is not in the {kind} alphabet", pos)
        chars.append(ch)
    pad_count = 0
    if pad_from >= 0:
        pad_count = sum(1 for ch in text[pad_from:] if ch == "=")
        tail = [c for c in text[pad_from:] if not (ignore_ws and c in _WS)]
        if any(c != "=" for c in tail):
            raise _Fail("enc_data_after_padding", "non-padding data after padding", pad_from)
    if padding == "forbid" and pad_count:
        raise _Fail("enc_bad_padding", f"{kind} text must not carry '=' padding", pad_from)
    n = len(chars)
    # data characters per final partial quantum that can arise from whole bytes (1 byte -> 2 chars, ...)
    ok_rem = {0, 2, 3} if bits == 6 else {0, 2, 4, 5, 7}
    rem = n % quantum_chars
    if rem not in ok_rem:
        raise _Fail("enc_bad_length", f"{n} data characters is not a possible {kind} length", min(n, len(text)))
    if pad_count:
        if n == 0:
            raise _Fail("enc_bad_padding", "'=' padding with no data characters before it", pad_from)
        if (n + pad_count) % quantum_chars != 0:
            raise _Fail("enc_bad_padding", f"wrong amount of '=' padding for {n} {kind} characters", pad_from)
    elif padding == "require" and rem != 0:
        raise _Fail("enc_bad_padding", f"{kind} text must be padded with '=' to a multiple of {quantum_chars}", len(text))
    out = bytearray()
    acc = nbits = 0
    for ch in chars:
        acc = (acc << bits) | index[ch]
        nbits += bits
        if nbits >= 8:
            nbits -= 8
            out.append((acc >> nbits) & 0xFF)
            acc &= (1 << nbits) - 1
    if acc:                                   # leftover bits must be zero: otherwise two texts map to one byte string
        raise _Fail("enc_noncanonical", "trailing bits are not zero (non-canonical encoding)", len(text) - pad_count - 1)
    return bytes(out)


def base64_encode(data: Any, *, url_safe: bool = False, padding: bool = True) -> Result:
    """Base64 (RFC 4648 §4) or, with ``url_safe=True``, base64url (§5)."""
    try:
        return ok(Str(_encode(_bytes_in(data), _B64URL if url_safe else _B64, 6, 4, bool(padding))))
    except _Fail as exc:
        return exc.result()


def base64_decode(text: Any, *, url_safe: bool = False, padding: str = "require", ignore_whitespace: bool = False,
                  binary: bool = False) -> Result:
    try:
        raw = _decode(_text_in(text), _B64URL if url_safe else _B64, 6, 4, padding, ignore_whitespace,
                      "base64url" if url_safe else "base64")
        return ok(_bytes_out(raw, binary))
    except _Fail as exc:
        return exc.result()


def base32_encode(data: Any, *, extended_hex: bool = False, padding: bool = True) -> Result:
    """Base32 (RFC 4648 §6) or base32hex (§7)."""
    try:
        return ok(Str(_encode(_bytes_in(data), _B32HEX if extended_hex else _B32, 5, 8, bool(padding))))
    except _Fail as exc:
        return exc.result()


def base32_decode(text: Any, *, extended_hex: bool = False, padding: str = "require", ignore_whitespace: bool = False,
                  binary: bool = False) -> Result:
    try:
        raw = _decode(_text_in(text), _B32HEX if extended_hex else _B32, 5, 8, padding, ignore_whitespace,
                      "base32hex" if extended_hex else "base32")
        return ok(_bytes_out(raw, binary))
    except _Fail as exc:
        return exc.result()


# ====================================================================== hex (Base16)
def hex_encode(data: Any, *, upper: bool = False) -> Result:
    try:
        digits = "0123456789ABCDEF" if upper else "0123456789abcdef"
        return ok(Str("".join(digits[b >> 4] + digits[b & 15] for b in _bytes_in(data))))
    except _Fail as exc:
        return exc.result()


def hex_decode(text: Any, *, ignore_whitespace: bool = False, binary: bool = False) -> Result:
    try:
        s = _text_in(text)
        digits: list = []
        for pos, ch in enumerate(s):
            if ignore_whitespace and ch in _WS:
                continue
            if ch not in _HEXDIGITS:
                raise _Fail("enc_bad_char", f"{ch!r} is not a hex digit", pos)
            digits.append(int(ch, 16))
        if len(digits) % 2:
            raise _Fail("enc_bad_length", "hex text needs an even number of digits", len(s))
        raw = bytes((digits[i] << 4) | digits[i + 1] for i in range(0, len(digits), 2))
        return ok(_bytes_out(raw, binary))
    except _Fail as exc:
        return exc.result()


# ====================================================================== URL percent-encoding (RFC 3986)
def url_encode(data: Any, *, safe: str = "", plus_for_space: bool = False) -> Result:
    """Percent-encode every byte except unreserved characters (``A-Za-z0-9-._~``) and those listed in ``safe``.

    With ``plus_for_space=True`` a space becomes ``+`` (``application/x-www-form-urlencoded``) instead of ``%20``."""
    try:
        if not isinstance(safe, str) or any(ord(c) > 127 or c == "%" for c in safe):
            raise _Fail("enc_bad_option", "safe must be ASCII characters other than '%'")
        keep = _UNRESERVED | set(safe)
        out: list = []
        for b in _bytes_in(data):
            c = chr(b)
            if b < 128 and c in keep:
                out.append(c)
            elif plus_for_space and c == " ":
                out.append("+")
            else:
                out.append(f"%{b:02X}")
        return ok(Str("".join(out)))
    except _Fail as exc:
        return exc.result()


def url_decode(text: Any, *, plus_as_space: bool = False, binary: bool = False) -> Result:
    """Decode ``%XX`` escapes. A lone or malformed ``%`` is an error (nothing is passed through silently)."""
    try:
        s = _text_in(text)
        raw = bytearray()
        i, n = 0, len(s)
        while i < n:
            ch = s[i]
            if ch == "%":
                h = s[i + 1:i + 3]
                if len(h) != 2 or any(c not in _HEXDIGITS for c in h):
                    raise _Fail("enc_bad_escape", f"'%' at index {i} is not followed by two hex digits", i)
                raw.append(int(h, 16))
                i += 3
            elif ch == "+" and plus_as_space:
                raw.append(0x20); i += 1
            else:
                raw += ch.encode("utf-8", errors="strict"); i += 1
        return ok(_bytes_out(bytes(raw), binary))
    except _Fail as exc:
        return exc.result()
    except UnicodeEncodeError:
        return err("enc_bad_type", "text contains an unencodable character (lone surrogate)")


def main() -> None:
    assert base64_encode("foobar").value == Str("Zm9vYmFy")
    assert base64_decode("Zm9vYg==").value == Str("foob")
    assert url_encode("a b/é").value == Str("a%20b%2F%C3%A9")
    assert not base64_decode("QR==").ok and not hex_decode("zz").ok
    print("WHISP-309_OK")
    print("PASS")


if __name__ == "__main__":
    main()
