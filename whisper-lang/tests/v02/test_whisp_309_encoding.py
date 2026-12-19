"""WHISP-309 acceptance tests: Base64 / Base32 / Hex / URL codecs.

Acceptance: "pytest tests/v02/test_whisp_309_encoding.py validates round-trips and bad-input Err."
References: the RFC 4648 section-10 test vectors (hard-coded) and Python's ``base64`` / ``urllib.parse`` (differential).
"""
import base64
import random
import sys
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import encoding_lib as e
from whisper_lang.stdlib.encoding_lib import (base32_decode, base32_encode, base64_decode, base64_encode, hex_decode, hex_encode,
                                              to_byte_list, url_decode, url_encode)
from whisper_lang.vm.values import Int, List, Result, Str


def val(r):
    assert isinstance(r, Result) and r.ok, r
    return r.value


def text(r):
    return val(r).text


def raw(r):
    return bytes(i.n for i in val(r).items)


def bad(r):
    assert isinstance(r, Result) and not r.ok, r
    d = {k.text: v for k, v in r.value.items}
    return d["code"].text, d["index"].n


# ---------------------------------------------------------------- RFC 4648 section 10 vectors
RFC = [(b"", "", "", "", ""), (b"f", "Zg==", "MY======", "CO======", "66"), (b"fo", "Zm8=", "MZXQ====", "CPNG====", "666F"),
       (b"foo", "Zm9v", "MZXW6===", "CPNMU===", "666F6F"), (b"foob", "Zm9vYg==", "MZXW6YQ=", "CPNMUOG=", "666F6F62"),
       (b"fooba", "Zm9vYmE=", "MZXW6YTB", "CPNMUOJ1", "666F6F6261"),
       (b"foobar", "Zm9vYmFy", "MZXW6YTBOI======", "CPNMUOJ1E8======", "666F6F626172")]


@pytest.mark.parametrize("data,b64,b32,b32hex,b16", RFC)
def test_rfc4648_vectors_encode_and_decode(data, b64, b32, b32hex, b16):
    assert text(base64_encode(data)) == b64 and raw(base64_decode(b64, binary=True)) == data
    assert text(base32_encode(data)) == b32 and raw(base32_decode(b32, binary=True)) == data
    assert text(base32_encode(data, extended_hex=True)) == b32hex and raw(base32_decode(b32hex, extended_hex=True, binary=True)) == data
    assert text(hex_encode(data, upper=True)) == b16 and raw(hex_decode(b16, binary=True)) == data
    assert text(hex_encode(data)) == b16.lower()


def test_decode_returns_text_by_default_and_bytes_on_request():
    assert val(base64_decode("Zm9vYmFy")) == Str("foobar")
    assert val(base64_decode("Zm9vYmFy", binary=True)) == List(tuple(Int(b) for b in b"foobar"))
    assert val(base64_decode("w6nigqzwn5iA")) == Str("é€😀")


# ---------------------------------------------------------------- differential vs Python's base64
def test_random_data_matches_python_base64_in_every_mode():
    rnd = random.Random(4648)
    for n in list(range(0, 70)) + [100, 255, 256, 257, 1000, 4097]:
        data = bytes(rnd.getrandbits(8) for _ in range(n))
        std = base64.b64encode(data).decode()
        assert text(base64_encode(data)) == std and raw(base64_decode(std, binary=True)) == data
        url = base64.urlsafe_b64encode(data).decode()
        assert text(base64_encode(data, url_safe=True)) == url and raw(base64_decode(url, url_safe=True, binary=True)) == data
        nopad = std.rstrip("=")
        assert text(base64_encode(data, padding=False)) == nopad
        assert raw(base64_decode(nopad, padding="forbid", binary=True)) == data
        assert raw(base64_decode(nopad, padding="optional", binary=True)) == data
        assert raw(base64_decode(std, padding="optional", binary=True)) == data
        b32 = base64.b32encode(data).decode()
        assert text(base32_encode(data)) == b32 and raw(base32_decode(b32, binary=True)) == data
        b32h = base64.b32hexencode(data).decode()
        assert text(base32_encode(data, extended_hex=True)) == b32h
        assert raw(base32_decode(b32h.rstrip("="), extended_hex=True, padding="forbid", binary=True)) == data
        assert text(hex_encode(data)) == base64.b16encode(data).decode().lower()
        assert raw(hex_decode(base64.b16encode(data).decode(), binary=True)) == data
        assert raw(hex_decode(data.hex(), binary=True)) == data


def test_inputs_may_be_str_byte_list_or_python_bytes():
    want = text(base64_encode("héllo"))
    assert text(base64_encode("héllo".encode())) == want
    assert text(base64_encode(bytearray("héllo".encode()))) == want
    assert text(base64_encode(memoryview("héllo".encode()))) == want
    assert text(base64_encode(Str("héllo"))) == want
    assert text(base64_encode(to_byte_list("héllo".encode()))) == want


# ---------------------------------------------------------------- strict base64/base32 decoding errors
@pytest.mark.parametrize("s,code", [
    ("Zm9v!mFy", "enc_bad_char"), ("Zm9v YmFy", "enc_bad_char"), ("Zm9v\nYmFy", "enc_bad_char"), ("Zm9vYmF-", "enc_bad_char"),
    ("Zg=", "enc_bad_padding"), ("Zg===", "enc_bad_padding"), ("Zm8==", "enc_bad_padding"), ("Zg", "enc_bad_padding"),
    ("Z", "enc_bad_length"), ("Zm9vY", "enc_bad_length"), ("Zg==Zg==", "enc_data_after_padding"), ("Zg=a", "enc_data_after_padding"),
    ("QR==", "enc_noncanonical"), ("Zm9=", "enc_noncanonical"), ("====", "enc_bad_padding"), ("=", "enc_bad_padding"),
])
def test_bad_base64_is_an_err_with_a_precise_code(s, code):
    assert bad(base64_decode(s))[0] == code, s


def test_error_indexes_point_at_the_offending_character():
    assert bad(base64_decode("Zm9v!mFy")) == ("enc_bad_char", 4)
    assert bad(base64_decode("Zg==Zg==")) == ("enc_data_after_padding", 4)
    assert bad(hex_decode("12zz")) == ("enc_bad_char", 2)
    assert bad(url_decode("ab%2")) == ("enc_bad_escape", 2)


def test_padding_modes_and_url_alphabet_are_not_interchangeable():
    assert bad(base64_decode("Zg", padding="require"))[0] == "enc_bad_padding"
    assert bad(base64_decode("Zg==", padding="forbid"))[0] == "enc_bad_padding"
    assert bad(base64_decode("Zg", padding="sometimes"))[0] == "enc_bad_option"
    assert bad(base64_decode("-_-_", url_safe=False))[0] == "enc_bad_char"
    assert bad(base64_decode("+/+/", url_safe=True))[0] == "enc_bad_char"
    assert raw(base64_decode("+/+/", binary=True)) == base64.b64decode("+/+/")


def test_ignore_whitespace_enables_mime_style_wrapping():
    data = bytes(range(200))
    wrapped = "\r\n".join(base64.b64encode(data).decode()[i:i + 76] for i in range(0, 268, 76))
    assert bad(base64_decode(wrapped))[0] == "enc_bad_char"
    assert raw(base64_decode(wrapped, ignore_whitespace=True, binary=True)) == data
    assert raw(hex_decode("de ad\nbe\tef", ignore_whitespace=True, binary=True)) == bytes.fromhex("deadbeef")
    assert bad(hex_decode("de ad"))[0] == "enc_bad_char"


def test_bad_base32_hex_and_decoded_text_cases():
    for s, code in [("MZXW6YT1", "enc_bad_char"), ("mzxw6ytb", "enc_bad_char"), ("MZXW6Y=B", "enc_data_after_padding"),
                    ("MZXW6", "enc_bad_padding"), ("M", "enc_bad_length"), ("MZXW6YQ", "enc_bad_padding"), ("MZ======", "enc_noncanonical")]:
        assert bad(base32_decode(s))[0] == code, s
    assert bad(hex_decode("abc"))[0] == "enc_bad_length" and bad(hex_decode("zz"))[0] == "enc_bad_char"
    assert text(hex_decode("48656C6c6F")) == "Hello"                                           # mixed-case digits accepted
    assert bad(base64_decode("/w=="))[0] == "enc_not_utf8"                                      # 0xFF is not UTF-8
    assert raw(base64_decode("/w==", binary=True)) == b"\xff"
    assert bad(hex_decode("c3"))[0] == "enc_not_utf8" and bad(hex_decode("c3"))[1] == 0


def test_wrong_input_types_never_raise():
    for fn in (base64_encode, base32_encode, hex_encode, url_encode):
        for badval in (123, None, 1.5, ["a"], {"a": 1}, List((Int(256),)), List((Int(-1),)), List((Str("x"),))):
            assert bad(fn(badval))[0] == "enc_bad_type", (fn.__name__, badval)
    for fn in (base64_decode, base32_decode, hex_decode, url_decode):
        for badval in (123, None, b"abc", ["a"]):
            assert bad(fn(badval))[0] == "enc_bad_type", (fn.__name__, badval)
    assert bad(base64_encode(List((Int(1), Int(300)))))[1] == 1                                # index of the bad element


# ---------------------------------------------------------------- URL percent-encoding
def test_url_encode_known_values():
    assert text(url_encode("abc-._~XYZ019")) == "abc-._~XYZ019"
    assert text(url_encode("a b&c=d/é€😀")) == "a%20b%26c%3Dd%2F%C3%A9%E2%82%AC%F0%9F%98%80"
    assert text(url_encode("a b", plus_for_space=True)) == "a+b" and text(url_encode("a+b", plus_for_space=True)) == "a%2Bb"
    assert text(url_encode("a/b c", safe="/")) == "a/b%20c"
    assert text(url_encode(b"\x00\xff")) == "%00%FF" and text(url_encode("")) == ""
    for badsafe in ("é", "%", 5):
        assert bad(url_encode("x", safe=badsafe))[0] == "enc_bad_option"


def test_url_decode_known_values_and_errors():
    assert text(url_decode("a%20b%26c%3Dd%2F%C3%A9")) == "a b&c=d/é"
    assert text(url_decode("a+b")) == "a+b" and text(url_decode("a+b%2Bc", plus_as_space=True)) == "a b+c"
    assert text(url_decode("%e2%82%ac")) == "€"                                                  # lowercase hex is fine
    assert raw(url_decode("%00%FF", binary=True)) == b"\x00\xff"
    for s, code, idx in [("%", "enc_bad_escape", 0), ("abc%", "enc_bad_escape", 3), ("%zz", "enc_bad_escape", 0),
                         ("%4", "enc_bad_escape", 0), ("a%G1b", "enc_bad_escape", 1), ("%FF", "enc_not_utf8", 0), ("%C3%28", "enc_not_utf8", 0)]:
        assert bad(url_decode(s)) == (code, idx), s
    assert bad(url_decode("\ud800"))[0] == "enc_bad_type"


def test_url_round_trip_and_agreement_with_urllib_on_random_text():
    rnd = random.Random(3986)
    alphabet = "abcXYZ019 -._~!*'();:@&=+$,/?#[]%\"<>\\^`{|}é€😀\n\t"
    for _ in range(600):
        s = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 24)))
        enc = text(url_encode(s))
        assert enc == urllib.parse.quote(s, safe=""), s
        assert text(url_decode(enc)) == s == urllib.parse.unquote(enc, errors="strict")
        encp = text(url_encode(s, plus_for_space=True))
        assert encp == urllib.parse.quote_plus(s, safe="") and text(url_decode(encp, plus_as_space=True)) == s
        assert all(c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~%+" for c in encp)
        kept = text(url_encode(s, safe="/:@"))
        assert kept == urllib.parse.quote(s, safe="/:@") and text(url_decode(kept)) == s


def test_every_codec_round_trips_arbitrary_strings_and_bytes():
    rnd = random.Random(1)
    for _ in range(300):
        data = bytes(rnd.getrandbits(8) for _ in range(rnd.randint(0, 40)))
        for enc, dec, kw in [(base64_encode, base64_decode, {}), (base64_encode, base64_decode, {"url_safe": True}),
                             (base32_encode, base32_decode, {}), (base32_encode, base32_decode, {"extended_hex": True}),
                             (hex_encode, hex_decode, {}), (url_encode, url_decode, {})]:
            assert raw(dec(val(enc(data, **kw)), binary=True, **kw)) == data, (enc.__name__, kw, data)
    for s in ("", "plain", "é€😀 mixed ÅÄÖ", "line1\nline2\r\n", "\x00nul"):
        for enc, dec in [(base64_encode, base64_decode), (base32_encode, base32_decode), (hex_encode, hex_decode), (url_encode, url_decode)]:
            assert val(dec(val(enc(s)))) == Str(s), (enc.__name__, s)


def test_large_input_is_fast_and_exact():
    import time
    data = bytes(random.Random(5).getrandbits(8) for _ in range(300_000))
    t0 = time.perf_counter()
    enc = text(base64_encode(data))
    assert enc == base64.b64encode(data).decode() and raw(base64_decode(enc, binary=True)) == data
    assert time.perf_counter() - t0 < 20


if __name__ == "__main__":
    rc = pytest.main([__file__, "-v", "-p", "no:cacheprovider"])
    if rc == 0:
        print("WHISP-309 PASS: base64/base32/hex/url codecs round-trip; bad input is Err")
    raise SystemExit(rc)
