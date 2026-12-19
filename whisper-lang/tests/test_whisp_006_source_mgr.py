"""WHISP-006: source manager - strict UTF-8 loading and exact byte-offset -> (file_id, line, col) spans.

Acceptance: ``pytest tests/test_whisp_006_source_mgr.py`` verifies multi-line Unicode span accuracy.

Every position check is made against an independent brute-force reference (``oracle``) that walks the text one
character at a time and shares no code with the module under test.

Run:  python tests/test_whisp_006_source_mgr.py     (or pytest)
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend import source_mgr as sm  # noqa: E402
from whisper_lang.frontend.source_mgr import SourceError, SourceManager, Span  # noqa: E402

BOM = b"\xef\xbb\xbf"


# ============================================================================ independent oracle
def oracle(data: bytes) -> dict:
    """offset -> (line, col, byte_col, utf16_col) for every valid character boundary, plus EOF."""
    body_start = 3 if data.startswith(BOM) else 0
    text = data[body_start:].decode("utf-8")
    table = {}
    if body_start:
        table[0] = (1, 1, 1, 1)
    byte_off, line, col, bcol, ucol = body_start, 1, 1, 1, 1
    i = 0
    while True:
        table[byte_off] = (line, col, bcol, ucol)
        if i >= len(text):
            break
        ch = text[i]
        n = len(ch.encode("utf-8"))
        if ch == "\r" and i + 1 < len(text) and text[i + 1] == "\n":
            # CRLF is ONE terminator: the offset between the \r and the \n is not a position (not in the table).
            byte_off += 2
            i += 2
            line, col, bcol, ucol = line + 1, 1, 1, 1
            continue
        if ch in "\r\n":
            byte_off += n
            i += 1
            line, col, bcol, ucol = line + 1, 1, 1, 1
            continue
        byte_off += n
        i += 1
        col += 1
        bcol += n
        ucol += 2 if ord(ch) > 0xFFFF else 1
    return table


def oracle_lines(data: bytes) -> list:
    body = data[3 if data.startswith(BOM) else 0:].decode("utf-8")
    out, cur, i = [], [], 0
    while i < len(body):
        ch = body[i]
        if ch == "\r":
            out.append("".join(cur)); cur = []
            i += 2 if body[i + 1:i + 2] == "\n" else 1
            continue
        if ch == "\n":
            out.append("".join(cur)); cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


CORPORA = {
    "empty": b"",
    "one_newline": b"\n",
    "only_newlines": b"\n\r\n\r\r\n\n",
    "ascii_lf": b"let x = 1\nlet y = 2\n",
    "ascii_no_trailing_newline": b"let x = 1\nprint(x)",
    "crlf": b"a\r\nbb\r\nccc\r\n",
    "lone_cr": b"a\rbb\rccc",
    "mixed": b"one\r\ntwo\nthree\rfour\r\n\n\rfive",
    "unicode_bmp": "let 名前 = \"日本語\"\nlet café = \"naïve\"\n".encode(),
    "emoji_astral": "let s = \"🙂🙃\"\nprint(s) // 𝔘𝔫𝔦\n".encode(),
    "combining": "éé\nñ\n".encode(),
    "bom_ascii": BOM + b"let x = 1\nlet y = 2",
    "bom_unicode_crlf": BOM + "é\r\n日本\r\n🙂".encode(),
    "bom_only": BOM,
    "tabs": b"\tindent\n\t\tmore\n",
    "long_line": ("x" * 5000 + "é" * 5000 + "\n" + "🙂" * 2000).encode(),
}


@pytest.mark.parametrize("name", sorted(CORPORA))
def test_every_valid_offset_matches_the_oracle(name):
    data = CORPORA[name]
    sf = SourceManager().add_bytes(f"{name}.wh", data)
    table = oracle(data)
    for off, (line, col, bcol, ucol) in table.items():
        loc = sf.locate(off)
        assert (loc.line, loc.col, loc.byte_col, loc.utf16_col) == (line, col, bcol, ucol), (name, off)
        assert loc.file_id == sf.file_id and loc.offset == off and loc.path == f"{name}.wh"


@pytest.mark.parametrize("name", sorted(CORPORA))
def test_every_offset_round_trips_through_line_and_column(name):
    data = CORPORA[name]
    sf = SourceManager().add_bytes(f"{name}.wh", data)
    for off in oracle(data):
        loc = sf.locate(off)
        if off >= (3 if data.startswith(BOM) else 0):
            assert sf.offset_of(loc.line, loc.col) == off, (name, off, loc)
            assert sf.line_of(off) == loc.line


def test_offset_inside_a_crlf_terminator_is_rejected_but_lone_cr_and_lf_are_fine():
    sf = SourceManager().add_bytes("c.wh", b"ab\r\ncd\ref\nxy")
    with pytest.raises(SourceError) as e:
        sf.locate(3)                           # between \r and \n
    assert e.value.code == "OFFSET_IN_TERMINATOR" and e.value.offset == 3
    for ok in (2, 4, 6, 7, 9, 10):
        sf.locate(ok)
    # a \n that follows something other than \r is an ordinary position
    assert sf.locate(9).line == 3


@pytest.mark.parametrize("seed", range(12))
def test_random_unicode_files_match_the_oracle(seed):
    rng = random.Random(seed)
    alphabet = ["a", "Z", " ", "\t", "\n", "\r\n", "\r", "é", "ñ", "名", "前", "🙂", "𝔘", "́", "—", "{", "}"]
    text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 400)))
    data = (BOM if seed % 3 == 0 else b"") + text.encode("utf-8")
    sf = SourceManager().add_bytes("fuzz.wh", data)
    table = oracle(data)
    for off, expected in table.items():
        loc = sf.locate(off)
        assert (loc.line, loc.col, loc.byte_col, loc.utf16_col) == expected, (seed, off)
    assert sf.line_count == len(oracle_lines(data))
    for ln, want in enumerate(oracle_lines(data), 1):
        assert sf.line_text(ln) == want, (seed, ln)


def test_utf16_columns_match_an_independent_utf16_encoding():
    text = "a🙂b𝔘c\n🙂🙂x"
    data = text.encode()
    sf = SourceManager().add_bytes("u.wh", data)
    for line_no, line in enumerate(text.split("\n"), 1):
        start = sf.offset_of(line_no, 1)
        for k in range(len(line) + 1):
            off = start + len(line[:k].encode())
            assert sf.locate(off).utf16_col == len(line[:k].encode("utf-16-le")) // 2 + 1


# ============================================================================ literal expectations
def test_documented_example_multiline_unicode():
    src = "let a = 1\nlet 名前 = \"日本語 🙂\"\nprint(名前)\n"
    sf = SourceManager().add_text("x.wh", src)
    off = sf.data.index("日本語".encode())
    loc = sf.locate(off)
    assert (loc.line, loc.col, loc.byte_col) == (2, 11, 15)
    assert off == 10 + 14  # "let a = 1\n" is 10 bytes, then 14 bytes precede the string on line 2
    emoji = sf.data.index("🙂".encode())
    assert sf.locate(emoji).col == 15 and sf.locate(emoji + 4).col == 16
    assert sf.locate(emoji + 4).utf16_col == 17
    assert str(loc) == "x.wh:2:11"


def test_end_of_file_and_start_of_file_positions():
    sf = SourceManager().add_text("e.wh", "ab\ncd")
    assert (sf.locate(0).line, sf.locate(0).col) == (1, 1)
    end = sf.locate(len(sf))
    assert (end.line, end.col) == (2, 3)
    sf2 = SourceManager().add_text("n.wh", "ab\n")
    assert (sf2.locate(3).line, sf2.locate(3).col) == (2, 1) and sf2.line_count == 2


def test_terminators_belong_to_the_line_they_end():
    sf = SourceManager().add_bytes("t.wh", b"ab\r\ncd\ref\n")
    assert sf.locate(2).line == 1 and sf.locate(2).col == 3          # at the \r of CRLF
    assert sf.locate(4).line == 2 and sf.locate(4).col == 1          # first byte after CRLF
    assert sf.locate(6).line == 2 and sf.locate(6).col == 3          # at the lone \r
    assert sf.locate(7).line == 3
    assert [sf.line_text(i) for i in (1, 2, 3, 4)] == ["ab", "cd", "ef", ""]


def test_bom_does_not_occupy_a_column_but_offsets_still_count_its_bytes():
    sf = SourceManager().add_bytes("b.wh", BOM + b"xy\nz")
    assert sf.bom_len == 3 and sf.text == "xy\nz"
    assert (sf.locate(3).line, sf.locate(3).col) == (1, 1)
    assert (sf.locate(4).line, sf.locate(4).col) == (1, 2)
    assert (sf.locate(0).line, sf.locate(0).col) == (1, 1)
    assert sf.line_text(1) == "xy" and sf.slice(Span(sf.file_id, 3, 5)) == "xy"
    with pytest.raises(SourceError) as e:
        sf.locate(1)
    assert e.value.code == "OFFSET_IN_CHARACTER"


# ============================================================================ invalid positions
def test_offset_inside_a_multibyte_character_is_rejected():
    sf = SourceManager().add_text("m.wh", "a日b🙂")
    for bad in (2, 3, 6, 7, 8):
        with pytest.raises(SourceError) as e:
            sf.locate(bad)
        assert e.value.code == "OFFSET_IN_CHARACTER" and e.value.offset == bad
    for good in (0, 1, 4, 5, 9):
        sf.locate(good)


@pytest.mark.parametrize("bad", [-1, 99, 10**9, None, 1.5, "3", True])
def test_out_of_range_or_wrong_type_offsets(bad):
    sf = SourceManager().add_text("r.wh", "abc")
    with pytest.raises(SourceError) as e:
        sf.locate(bad)
    assert e.value.code in ("OFFSET_OUT_OF_RANGE", "OFFSET_INVALID")


def test_offset_of_validates_line_and_column():
    sf = SourceManager().add_text("o.wh", "ab\ncd")
    for line, col in ((0, 1), (3, 1), (1, 0), (1, 5), (2, 4), (True, 1), (1, "1"), (1.5, 1)):
        with pytest.raises(SourceError) as e:
            sf.offset_of(line, col)
        assert e.value.code == "POSITION_INVALID", (line, col)
    assert sf.offset_of(1, 3) == 2 and sf.offset_of(2, 3) == 5   # one past the last character is allowed


# ============================================================================ spans
def test_span_text_and_locations_across_lines():
    sf = SourceManager().add_text("s.wh", "ab\r\n日本語\n🙂x")
    start = sf.data.index("本".encode())
    end = sf.data.index("x".encode())
    span = Span(sf.file_id, start, end)
    a, b = sf.locate_span(span)
    assert (a.line, a.col, b.line, b.col) == (2, 2, 3, 2)
    assert sf.slice(span) == "本語\n🙂"
    assert len(span) == end - start and not span.empty and span.contains(start) and not span.contains(end)


def test_span_validation_and_join():
    with pytest.raises(SourceError):
        Span(0, 5, 4)
    with pytest.raises(SourceError):
        Span(0, -1, 2)
    assert Span(0, 3, 3).empty
    assert Span(0, 2, 5).join(Span(0, 4, 9)) == Span(0, 2, 9)
    with pytest.raises(SourceError) as e:
        Span(0, 1, 2).join(Span(1, 1, 2))
    assert e.value.code == "SPAN_CROSS_FILE"
    assert sorted([Span(0, 5, 6), Span(0, 1, 2)])[0] == Span(0, 1, 2)


def test_span_against_the_wrong_file_or_past_the_end():
    mgr = SourceManager()
    a, b = mgr.add_text("a.wh", "hello"), mgr.add_text("b.wh", "hi")
    with pytest.raises(SourceError) as e:
        a.slice(Span(b.file_id, 0, 1))
    assert e.value.code == "SPAN_WRONG_FILE"
    with pytest.raises(SourceError) as e:
        b.locate_span(Span(b.file_id, 0, 99))
    assert e.value.code == "OFFSET_OUT_OF_RANGE"
    with pytest.raises(SourceError):
        mgr.add_text("c.wh", "日").slice(Span(2, 0, 1))


def test_format_span_for_diagnostics():
    mgr = SourceManager()
    sf = mgr.add_text("f.wh", "let x = 1\nlet y\n")
    assert mgr.format(Span(sf.file_id, 4, 5)) == "f.wh:1:5-6"
    assert mgr.format(Span(sf.file_id, 4, 4)) == "f.wh:1:5"
    assert mgr.format(Span(sf.file_id, 4, 14)) == "f.wh:1:5-2:5"


# ============================================================================ UTF-8 validation
@pytest.mark.parametrize("data,code,line,col", [
    (b"let x = \xff\n", "SOURCE_INVALID_UTF8", 1, 9),
    (b"ok\nbad \xc0\x80 overlong\n", "SOURCE_INVALID_UTF8", 2, 5),
    (b"a\n\xed\xa0\x80 surrogate", "SOURCE_INVALID_UTF8", 2, 1),
    (b"x\r\ny\r\nz \xe6\x97", "SOURCE_INVALID_UTF8", 3, 3),         # truncated multi-byte sequence at EOF
    (b"\xf8\x88\x80\x80\x80", "SOURCE_INVALID_UTF8", 1, 1),         # 5-byte form
    (b"\xe6\x97\xa5\x80", "SOURCE_INVALID_UTF8", 1, 2),             # stray continuation after a good char
    (b"line1\nli\x00ne2", "SOURCE_NUL_BYTE", 2, 3),
    (b"\x00", "SOURCE_NUL_BYTE", 1, 1),
    (BOM + b"ab\xff", "SOURCE_INVALID_UTF8", 1, 3),                 # BOM does not shift the column
])
def test_invalid_sources_are_rejected_with_the_exact_position(data, code, line, col):
    with pytest.raises(SourceError) as e:
        SourceManager().add_bytes("bad.wh", data)
    err = e.value
    assert (err.code, err.line, err.col) == (code, line, col)
    assert err.path == "bad.wh" and f"bad.wh:{line}:{col}:" in str(err)


def test_first_error_wins_when_nul_and_bad_utf8_both_present():
    with pytest.raises(SourceError) as e:
        SourceManager().add_bytes("x.wh", b"ab\x00cd\xff")
    assert e.value.code == "SOURCE_NUL_BYTE"
    with pytest.raises(SourceError) as e:
        SourceManager().add_bytes("x.wh", b"ab\xffcd\x00")
    assert e.value.code == "SOURCE_INVALID_UTF8"


def test_valid_edge_utf8_is_accepted():
    for text in ("\U0010ffff", "퟿", "", "\u0080", "߿ࠀ", "é" * 10000):
        sf = SourceManager().add_text("v.wh", text)
        assert sf.text == text


def test_unencodable_text_and_wrong_types():
    mgr = SourceManager()
    with pytest.raises(SourceError) as e:
        mgr.add_text("lone.wh", "bad \ud800 surrogate")
    assert e.value.code == "SOURCE_INVALID_UTF8"
    for bad in (None, 5, b"bytes"):
        with pytest.raises(SourceError) as e:
            mgr.add_text("t.wh", bad)
        assert e.value.code == "SOURCE_INVALID"
    with pytest.raises(SourceError):
        mgr.add_bytes("t.wh", "text")


def test_size_limit():
    mgr = SourceManager(max_bytes=10)
    mgr.add_bytes("ok.wh", b"x" * 10)
    with pytest.raises(SourceError) as e:
        mgr.add_bytes("big.wh", b"x" * 11)
    assert e.value.code == "SOURCE_TOO_LARGE"


# ============================================================================ files on disk
def test_load_real_files_assign_stable_ids_and_dedupe(tmp_path):
    p1, p2 = tmp_path / "a.wh", tmp_path / "b.wh"
    p1.write_bytes("let a = 1\n".encode())
    p2.write_bytes("let 名 = 2\n".encode())
    mgr = SourceManager()
    a, b = mgr.load(p1), mgr.load(str(p2))
    assert (a.file_id, b.file_id) == (0, 1) and len(mgr) == 2
    assert mgr.load(p1).file_id == 0 and mgr.load(p1) is a            # unchanged content: same id
    assert mgr.get(1) is b and a.has_wh_extension
    assert mgr.locate(1, b.data.index("名".encode())).col == 5


def test_changed_file_gets_a_new_id_and_old_spans_stay_valid(tmp_path):
    p = tmp_path / "m.wh"
    p.write_bytes(b"let x = 1\n")
    mgr = SourceManager()
    old = mgr.load(p)
    p.write_bytes(b"let longer_name = 1\n")
    new = mgr.load(p)
    assert new.file_id != old.file_id and len(mgr) == 2
    assert mgr.text(Span(old.file_id, 4, 5)) == "x" and mgr.text(Span(new.file_id, 4, 15)) == "longer_name"


def test_load_errors(tmp_path):
    mgr = SourceManager()
    with pytest.raises(SourceError) as e:
        mgr.load(tmp_path / "ghost.wh")
    assert e.value.code == "SOURCE_NOT_FOUND"
    with pytest.raises(SourceError) as e:
        mgr.load(tmp_path)
    assert e.value.code == "SOURCE_NOT_A_FILE"
    big = tmp_path / "big.wh"
    big.write_bytes(b"x" * 100)
    with pytest.raises(SourceError) as e:
        SourceManager(max_bytes=50).load(big)
    assert e.value.code == "SOURCE_TOO_LARGE"
    bad = tmp_path / "bad.wh"
    bad.write_bytes(b"ok\n\xff")
    with pytest.raises(SourceError) as e:
        mgr.load(bad)
    assert (e.value.code, e.value.line, e.value.col) == ("SOURCE_INVALID_UTF8", 2, 1) and str(bad) in str(e.value)
    for weird in (None, 5):
        with pytest.raises(SourceError):
            mgr.load(weird)
    assert len(mgr) == 0     # nothing half-registered


def test_extension_is_reported_not_enforced(tmp_path):
    p = tmp_path / "script.txt"
    p.write_text("x\n")
    sf = SourceManager().load(p)
    assert sf.has_wh_extension is False
    assert SourceManager().add_text("UPPER.WH", "x").has_wh_extension is True


def test_unknown_file_ids():
    mgr = SourceManager()
    mgr.add_text("a.wh", "x")
    for bad in (-1, 1, 99, None, True, "0"):
        with pytest.raises(SourceError) as e:
            mgr.get(bad)
        assert e.value.code == "FILE_UNKNOWN"


def test_in_memory_files_are_never_deduplicated():
    mgr = SourceManager()
    assert mgr.add_text("r.wh", "same").file_id != mgr.add_text("r.wh", "same").file_id


def test_digest_identifies_content():
    mgr = SourceManager()
    a, b, c = mgr.add_text("a", "x"), mgr.add_text("b", "x"), mgr.add_text("c", "y")
    assert a.digest == b.digest != c.digest and len(a.digest) == 64


def test_concurrent_loads_get_distinct_ids():
    import threading
    mgr = SourceManager()
    ids, errs = [], []

    def work(i):
        try:
            ids.append(mgr.add_text(f"t{i}.wh", f"let v = {i}\n" * 50).file_id)
        except Exception as exc:  # noqa: BLE001
            errs.append(repr(exc))

    ts = [threading.Thread(target=work, args=(i,)) for i in range(32)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errs == [] and sorted(ids) == list(range(32))


def test_large_file_locates_quickly_and_correctly():
    line = "let value = 1 // é日🙂\n"
    data = (line * 50000).encode()
    sf = SourceManager().add_bytes("big.wh", data)
    n = len(line.encode())
    assert sf.line_count == 50001
    for k in (0, 1, 24999, 49999):
        loc = sf.locate(k * n + len("let value = 1 // ".encode()))
        assert (loc.line, loc.col) == (k + 1, 18)


def test_self_demo_prints_pass_token(capsys):
    assert sm.main([]) == 0
    assert sm.PASS_TOKEN in capsys.readouterr().out


def main() -> int:
    rc = int(pytest.main([__file__, "-q", "-p", "no:cacheprovider"]))
    if rc == 0:
        print("WHISP-006 PASS: source manager - strict UTF-8 and exact multi-line Unicode span mapping (pytest suite green)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
