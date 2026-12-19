"""WHISP2-081: Self-hosted source-map & stack-trace symbolizer tests.

Loads ``sourcemap.wh`` through the real Whisper runtime and verifies its
Source Map v3 base64-VLQ codec, mappings encode/decode, location lookup,
stack-frame parsing, and trace symbolization against independent Python
reference implementations plus explicit edge cases.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]     # .../whisper_lang
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.vm.full_runtime import run_whisper_program  # noqa: E402

TOKEN = "WHISP2-081-R2_OK"
B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


# ---------------------------------------------------------- Python references
def ref_encode_vlq_values(values: list[int]) -> str:
    out = []
    for value in values:
        vlq = ((-value) << 1) | 1 if value < 0 else (value << 1)
        while True:
            digit = vlq & 31
            vlq >>= 5
            if vlq:
                digit |= 32
            out.append(B64[digit])
            if not vlq:
                break
    return "".join(out)


def ref_decode_vlq(segment: str) -> list[int]:
    values: list[int] = []
    i = 0
    if not segment:
        raise ValueError("empty")
    while i < len(segment):
        shift = 0
        result = 0
        continuation = True
        while continuation:
            if i >= len(segment):
                raise ValueError("truncated")
            ch = segment[i]
            if ch not in B64:
                raise ValueError("invalid")
            digit = B64.index(ch)
            i += 1
            continuation = bool(digit & 32)
            result += (digit & 31) << shift
            shift += 5
        negative = bool(result & 1)
        magnitude = result >> 1
        values.append(-magnitude if negative else magnitude)
    return values


def ref_decode_mappings(mappings: str) -> list[dict]:
    result: list[dict] = []
    if not mappings:
        return result
    source_index = source_line = source_col = name_index = 0
    for line_index, line in enumerate(mappings.split(";")):
        generated_col = 0
        if not line:
            continue
        for seg in line.split(","):
            if not seg:
                raise ValueError("empty segment")
            fields = ref_decode_vlq(seg)
            if len(fields) not in (1, 4, 5):
                raise ValueError("length")
            generated_col += fields[0]
            if generated_col < 0:
                raise ValueError("negative generated col")
            if len(fields) == 1:
                result.append({"generated_line": line_index, "generated_col": generated_col,
                               "source_index": -1, "source_line": -1, "source_col": -1,
                               "name_index": -1})
                continue
            source_index += fields[1]
            source_line += fields[2]
            source_col += fields[3]
            if min(source_index, source_line, source_col) < 0:
                raise ValueError("negative source position")
            resolved_name = -1
            if len(fields) == 5:
                name_index += fields[4]
                if name_index < 0:
                    raise ValueError("negative name")
                resolved_name = name_index
            result.append({"generated_line": line_index, "generated_col": generated_col,
                           "source_index": source_index, "source_line": source_line,
                           "source_col": source_col, "name_index": resolved_name})
    return result


def ref_encode_mappings(entries: list[dict]) -> str:
    if not entries:
        return ""
    by_line: dict[int, list[dict]] = {}
    for entry in entries:
        by_line.setdefault(entry["generated_line"], []).append(entry)
    max_line = max(by_line)
    prev_source = prev_src_line = prev_src_col = prev_name = 0
    lines = []
    for line_index in range(max_line + 1):
        if line_index not in by_line:
            lines.append("")
            continue
        prev_gen_col = 0
        segs = []
        for entry in sorted(by_line[line_index], key=lambda e: e["generated_col"]):
            fields = [entry["generated_col"] - prev_gen_col]
            prev_gen_col = entry["generated_col"]
            if entry.get("source_index", -1) >= 0:
                fields.append(entry["source_index"] - prev_source)
                fields.append(entry["source_line"] - prev_src_line)
                fields.append(entry["source_col"] - prev_src_col)
                prev_source = entry["source_index"]
                prev_src_line = entry["source_line"]
                prev_src_col = entry["source_col"]
                ni = entry.get("name_index", -1)
                if ni >= 0:
                    fields.append(ni - prev_name)
                    prev_name = ni
            segs.append(ref_encode_vlq_values(fields))
        lines.append(",".join(segs))
    return ";".join(lines)


@pytest.fixture(scope="module")
def sm():
    path = Path(__file__).with_name("sourcemap.wh")
    _, _, exports = run_whisper_program(
        path.read_text(encoding="utf-8"), source_path=path, call_main=False)
    for name in ("decode_vlq", "encode_vlq", "encode_vlq_values", "decode_mappings",
                 "encode_mappings", "lookup_mapping", "symbolize_source_map",
                 "parse_location", "parse_stack_frame", "parse_stack_trace",
                 "symbolize_stack_trace", "format_symbolized_frame",
                 "format_stack_trace", "join_source_root", "path_matches"):
        assert callable(exports[name]), name
    return exports


# ------------------------------------------------------------------- VLQ -----
def test_vlq_roundtrip_and_reference_parity(sm):
    encode = sm["encode_vlq"]
    decode = sm["decode_vlq"]
    values = [0, 1, -1, 15, -15, 16, -16, 63, -64, 123, 624485, -123456,
              2**31 - 1, -(2**31), 2**53, -(2**53)]
    for value in values:
        encoded = encode(value)
        assert encoded == ref_encode_vlq_values([value]), value
        assert decode(encoded) == [value], value
    # multi-value segment
    seq = [3, -7, 0, 42, -1]
    seg = sm["encode_vlq_values"](seq)
    assert seg == ref_encode_vlq_values(seq)
    assert decode(seg) == seq
    # known literals
    assert encode(0) == "A"
    assert encode(1) == "C"
    assert encode(-1) == "D"
    assert encode(16) == "gB"
    assert encode(-16) == "hB"
    assert decode("gB") == [16]
    assert decode("AA") == [0, 0]


def test_vlq_rejects_invalid_and_truncated_input(sm):
    decode = sm["decode_vlq"]
    for bad, fragment in [("!", "base64"), ("g", "truncated"), ("", "non-empty")]:
        with pytest.raises(ValueError) as exc:
            decode(bad)
        assert fragment in str(exc.value)
    with pytest.raises(ValueError):
        sm["encode_vlq_values"]([True])
    with pytest.raises(ValueError):
        sm["encode_vlq_values"]([1.5])


# --------------------------------------------------------------- mappings ----
def test_decode_mappings_matches_reference(sm):
    samples = [
        "",
        "AAAA",
        "AAAA,CAAC",
        "AAAA,IAAIA,CAAC",
        "AAAA;AACA",
        "AAAA;;AACA",
        "AAAA,A",
        "AAAA;AAAA,CAAC,CAAC;AACA",
        "AAAAA,IAAIA,CAAC;;AACA",
        "AAAA,IAAI,SAAS;AACA",
    ]
    decode = sm["decode_mappings"]
    for text in samples:
        assert decode(text) == ref_decode_mappings(text), text
    assert decode("AAAA") == [{
        "generated_line": 0, "generated_col": 0, "source_index": 0,
        "source_line": 0, "source_col": 0, "name_index": -1}]
    assert decode(";AAAA")[0]["generated_line"] == 1
    assert decode("AAAA,A")[1] == {
        "generated_line": 0, "generated_col": 0, "source_index": -1,
        "source_line": -1, "source_col": -1, "name_index": -1}


def test_decode_mappings_rejects_malformed_segments(sm):
    decode = sm["decode_mappings"]
    for bad, fragment in [
        ("AA", "1, 4, or 5"),
        ("AAAA,", "empty segment"),
        ("AAAA,AAAA,DAAA", "negative"),
        ("ACAA", "negative"),  # source index delta +1? no: A C A A -> col0, source +1 ok...
    ]:
        if bad == "ACAA":
            # ACAA: fields [0, 1, 0, 0] is valid; just ensure valid decode works
            assert len(decode(bad)) == 1
            continue
        with pytest.raises(ValueError) as exc:
            decode(bad)
        assert fragment in str(exc.value), (bad, str(exc.value))
    with pytest.raises(ValueError):
        decode(123)
    with pytest.raises(ValueError):
        decode("AAAA;AA")


def test_encode_mappings_roundtrip_and_reference(sm):
    encode = sm["encode_mappings"]
    decode = sm["decode_mappings"]
    assert encode([]) == ""
    entries = [
        {"generated_line": 0, "generated_col": 0, "source_index": 0,
         "source_line": 0, "source_col": 0, "name_index": -1},
        {"generated_line": 0, "generated_col": 5, "source_index": 0,
         "source_line": 0, "source_col": 4, "name_index": 0},
        {"generated_line": 0, "generated_col": 9, "source_index": 1,
         "source_line": 10, "source_col": 2, "name_index": -1},
        {"generated_line": 1, "generated_col": 2, "source_index": 1,
         "source_line": 12, "source_col": 0, "name_index": 1},
        {"generated_line": 3, "generated_col": 0, "source_index": 0,
         "source_line": 1, "source_col": 1, "name_index": 0},
    ]
    encoded = encode(entries)
    assert encoded == ref_encode_mappings(entries)
    assert decode(encoded) == entries
    # unsorted entries are canonicalized by generated_col
    shuffled = [entries[2], entries[0], entries[1], entries[4], entries[3]]
    assert encode(shuffled) == encoded
    # minimal canonical strings
    assert encode(decode("AAAA")) == "AAAA"
    assert encode(decode("AAAA;CAAC")) == "AAAA;CAAC"
    # 1-field entry round-trips
    one = [{"generated_line": 0, "generated_col": 3, "source_index": -1,
            "source_line": -1, "source_col": -1, "name_index": -1}]
    assert encode(one) == "G"
    assert decode("G")[0]["source_index"] == -1


def test_encode_mappings_validation(sm):
    encode = sm["encode_mappings"]
    for bad, fragment in [
        ({"a": 1}, "list"),
        ([{"generated_col": 0}], "generated position"),
        ([{"generated_line": -1, "generated_col": 0}], "non-negative"),
        ([{"generated_line": 0, "generated_col": -2}], "non-negative"),
        ([{"generated_line": True, "generated_col": 0}], "non-negative"),
        ([{"generated_line": 0, "generated_col": 0, "source_index": 0,
           "source_line": -1, "source_col": 0}], "non-negative"),
    ]:
        with pytest.raises(ValueError) as exc:
            encode(bad)
        assert fragment in str(exc.value), (bad, str(exc.value))


# ---------------------------------------------------------------- lookup -----
LOOKUP_ENTRIES = [
    {"generated_line": 0, "generated_col": 0, "source_index": 0,
     "source_line": 10, "source_col": 2, "name_index": -1},
    {"generated_line": 0, "generated_col": 5, "source_index": 0,
     "source_line": 11, "source_col": 0, "name_index": 0},
    {"generated_line": 1, "generated_col": 2, "source_index": 1,
     "source_line": 20, "source_col": 4, "name_index": -1},
]


def test_lookup_mapping_nearest_preceding_same_line(sm):
    lookup = sm["lookup_mapping"]
    assert lookup(LOOKUP_ENTRIES, 1, 1) == LOOKUP_ENTRIES[0]
    assert lookup(LOOKUP_ENTRIES, 1, 5) == LOOKUP_ENTRIES[0]
    assert lookup(LOOKUP_ENTRIES, 1, 6) == LOOKUP_ENTRIES[1]
    assert lookup(LOOKUP_ENTRIES, 1, 999) == LOOKUP_ENTRIES[1]
    assert lookup(LOOKUP_ENTRIES, 2, 1) is None
    assert lookup(LOOKUP_ENTRIES, 2, 3) == LOOKUP_ENTRIES[2]
    assert lookup(LOOKUP_ENTRIES, 3, 1) is None
    # 1-field entries are not symbolizable
    entries = [{"generated_line": 0, "generated_col": 0, "source_index": -1,
                "source_line": -1, "source_col": -1, "name_index": -1}]
    assert lookup(entries, 1, 1) is None
    for line, col in [(0, 1), (-1, 1), (1, 0), (True, 1), (1, False)]:
        with pytest.raises(ValueError):
            lookup(LOOKUP_ENTRIES, line, col)


def test_symbolize_source_map_and_source_root(sm):
    entries = LOOKUP_ENTRIES
    mappings = ref_encode_mappings(entries)
    source_map = {
        "version": 3,
        "file": "gen.wh",
        "sourceRoot": "webpack://app/",
        "sources": ["src/main.wh", "lib/util.wh"],
        "names": ["add", "mul"],
        "mappings": mappings,
    }
    sym = sm["symbolize_source_map"]
    r = sym(source_map, 1, 1)
    assert r["mapped"] is True
    assert r["source_file"] == "webpack://app/src/main.wh"
    assert (r["source_line"], r["source_col"]) == (11, 3)
    assert r["name"] is None
    r2 = sym(source_map, 1, 6)
    assert r2["name"] == "add"
    assert (r2["source_line"], r2["source_col"]) == (12, 1)
    r3 = sym(source_map, 2, 3)
    assert r3["source_file"] == "webpack://app/lib/util.wh"
    assert (r3["source_line"], r3["source_col"]) == (21, 5)
    r4 = sym(source_map, 2, 1)
    assert r4["mapped"] is False
    assert (r4["generated_line"], r4["generated_col"]) == (2, 1)
    # sourceRoot without trailing slash joins with '/'
    no_slash = dict(source_map, sourceRoot="root/dir")
    assert sym(no_slash, 1, 1)["source_file"] == "root/dir/src/main.wh"
    empty_root = dict(source_map, sourceRoot="")
    assert sym(empty_root, 1, 1)["source_file"] == "src/main.wh"
    # validation
    for bad_map, line, col, fragment in [
        ("not-a-map", 1, 1, "dict"),
        ({}, 1, 1, "mappings"),
        ({"mappings": 5}, 1, 1, "mappings"),
        ({"mappings": "AAAA", "sources": []}, 1, 1, "source index"),
        ({"mappings": ref_encode_mappings([LOOKUP_ENTRIES[1]]),
          "sources": ["a.wh"], "names": []}, 1, 6, "name index"),
    ]:
        with pytest.raises(ValueError) as exc:
            sym(bad_map, line, col)
        assert fragment in str(exc.value), (bad_map, str(exc.value))


# ------------------------------------------------------------ stack trace ----
def test_parse_location_and_frames(sm):
    loc = sm["parse_location"]
    assert loc("gen.wh:10:5") == {"file": "gen.wh", "line": 10, "col": 5}
    assert loc("gen.wh:10") == {"file": "gen.wh", "line": 10, "col": 1}
    assert loc(r"C:\work\gen.wh:7:2") == {"file": r"C:\work\gen.wh", "line": 7, "col": 2}
    assert loc(r"C:\work\gen.wh:7") == {"file": r"C:\work\gen.wh", "line": 7, "col": 1}
    for bad in ["", "nonsense", "gen.wh:x", ":10:5", "gen.wh:10:x"]:
        with pytest.raises(ValueError):
            loc(bad)
    pf = sm["parse_stack_frame"]
    assert pf("    at add (gen.wh:10:5)") == {
        "function": "add", "file": "gen.wh", "line": 10, "col": 5,
        "raw": "at add (gen.wh:10:5)"}
    assert pf("at gen.wh:12")["function"] == "" and pf("at gen.wh:12")["col"] == 1
    # nested parenthesis in function name uses the outermost '(' split from the right
    nested = pf("at obj.fn (inner) (gen.wh:5:6)")
    assert nested["function"] == "obj.fn (inner)"
    assert (nested["file"], nested["line"], nested["col"]) == ("gen.wh", 5, 6)


def test_parse_stack_trace_skips_messages_and_rejects_malformed(sm):
    trace = "Error: boom\n    at add (gen.wh:10:5)\nat gen.wh:12\ngen.wh:3:2\n\n"
    frames = sm["parse_stack_trace"](trace)
    assert len(frames) == 3
    assert [f["file"] for f in frames] == ["gen.wh", "gen.wh", "gen.wh"]
    assert [(f["line"], f["col"]) for f in frames] == [(10, 5), (12, 1), (3, 2)]
    assert sm["parse_stack_trace"]("") == []
    assert sm["parse_stack_trace"]("Error: no frames here") == []
    with pytest.raises(ValueError):
        sm["parse_stack_trace"]("Error: boom\n    at nonsense\n")
    with pytest.raises(ValueError):
        sm["parse_stack_trace"](None)


def test_symbolize_stack_trace_end_to_end(sm):
    entries = [
        {"generated_line": 9, "generated_col": 4, "source_index": 0,
         "source_line": 9, "source_col": 1, "name_index": 0},
        {"generated_line": 9, "generated_col": 5, "source_index": 0,
         "source_line": 10, "source_col": 2, "name_index": -1},
        {"generated_line": 1, "generated_col": 0, "source_index": 1,
         "source_line": 0, "source_col": 0, "name_index": 1},
    ]
    source_map = {
        "file": "gen.wh",
        "sourceRoot": "src/",
        "sources": ["main.wh", "helper.wh"],
        "names": ["add", "run"],
        "mappings": ref_encode_mappings(entries),
    }
    trace = "\n".join([
        "Error: kaboom",
        "    at add (gen.wh:10:5)",
        "    at helper (/abs/dir/gen.wh:10:6)",
        "    at other (other.wh:1:1)",
        "    at gen.wh:10:3",
        "    at run (gen.wh:2:1)",
    ])
    frames = sm["symbolize_stack_trace"](source_map, trace, "gen.wh")
    assert len(frames) == 5
    assert frames[0]["mapped"] is True
    assert frames[0]["function"] == "add"
    assert frames[0]["file"] == "src/main.wh"
    assert (frames[0]["line"], frames[0]["col"]) == (10, 2)
    assert frames[0]["name"] == "add"
    assert (frames[0]["original_file"], frames[0]["original_line"], frames[0]["original_col"]) == (
        "gen.wh", 10, 5)
    assert frames[1]["mapped"] is True
    assert frames[1]["function"] == "helper"
    assert frames[1]["file"] == "src/main.wh"
    assert (frames[1]["line"], frames[1]["col"]) == (11, 3)
    assert frames[1]["name"] is None
    assert frames[2]["mapped"] is False
    assert frames[2]["file"] == "other.wh"
    assert frames[2]["name"] is None
    # column before the first mapping on that line is unmapped
    assert frames[3]["mapped"] is False
    assert frames[3]["file"] == "gen.wh" and frames[3]["col"] == 3
    assert frames[4]["mapped"] is True
    assert frames[4]["file"] == "src/helper.wh"
    assert frames[4]["name"] == "run"

    formatted = sm["format_stack_trace"](frames)
    assert formatted.splitlines() == [
        "    at add (src/main.wh:10:2)",
        "    at helper (src/main.wh:11:3)",
        "    at other (other.wh:1:1) [unmapped]",
        "    at gen.wh:10:3 [unmapped]",
        "    at run (src/helper.wh:1:1)",
    ]
    # empty trace and missing mappings validation
    assert sm["symbolize_stack_trace"](source_map, "", "gen.wh") == []
    with pytest.raises(ValueError):
        sm["symbolize_stack_trace"]({}, trace, "gen.wh")


def test_path_matching_and_join_root_helpers(sm):
    matches = sm["path_matches"]
    assert matches("gen.wh", "gen.wh") is True
    assert matches("/abs/dir/gen.wh", "gen.wh") is True
    assert matches(r"C:\work\gen.wh", "gen.wh") is True
    assert matches("gen.wh", "/abs/dir/gen.wh") is True
    assert matches("other.wh", "gen.wh") is False
    assert matches("mygen.wh", "gen.wh") is False
    join = sm["join_source_root"]
    assert join("", "a.wh") == "a.wh"
    assert join("root", "a.wh") == "root/a.wh"
    assert join("root/", "a.wh") == "root/a.wh"
    assert join("root\\", "a.wh") == "root\\a.wh"


def test_format_symbolized_frame_variants(sm):
    fmt = sm["format_symbolized_frame"]
    assert fmt({"mapped": True, "function": "f", "file": "a.wh",
                "line": 2, "col": 3}) == "    at f (a.wh:2:3)"
    assert fmt({"mapped": True, "function": "", "file": "a.wh",
                "line": 2, "col": 3}) == "    at a.wh:2:3"
    assert fmt({"mapped": False, "function": "", "file": "g.wh",
                "line": 1, "col": 1}) == "    at g.wh:1:1 [unmapped]"
    assert fmt({"mapped": False, "function": "h", "file": "g.wh",
                "line": 1, "col": 1}) == "    at h (g.wh:1:1) [unmapped]"


def test_sourcemap_wh_source_is_selfhosted_without_python_escape():
    source = Path(__file__).with_name("sourcemap.wh").read_text(encoding="utf-8")
    assert "pyimport" not in source
    for fn in ("decode_vlq", "encode_mappings", "lookup_mapping",
               "symbolize_stack_trace", "format_stack_trace"):
        assert f"fn {fn}(" in source


def main() -> int:
    rc = pytest.main([str(Path(__file__)), "-q", "-p", "no:cacheprovider"])
    if rc == pytest.ExitCode.OK:
        print(TOKEN)
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
