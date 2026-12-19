"""WHISP-513 acceptance tests: JS source-map v3 generator."""

import pytest

from whisper_lang.codegen.js_sourcemap import (
    SourceMapBuilder,
    decode_mappings,
    decode_vlq,
    encode_vlq,
    lookup,
)


def test_vlq_known_answer_vectors():
    assert encode_vlq(0) == "A"
    assert encode_vlq(1) == "C"
    assert encode_vlq(-1) == "D"
    assert encode_vlq(16) == "gB"
    assert encode_vlq(-16) == "hB"
    assert encode_vlq(-5) == "L"  # zigzag 11 -> base64 index 11


def test_vlq_round_trips():
    for value in (0, 1, -1, 2, -2, 15, 16, -16, 31, 32, -33, 255, -4096, 123456, -987654):
        encoded = encode_vlq(value)
        decoded, pos = decode_vlq(encoded)
        assert decoded == value
        assert pos == len(encoded)


def test_vlq_rejects_garbage():
    with pytest.raises(ValueError):
        decode_vlq("!")
    with pytest.raises(ValueError):
        decode_vlq("g")  # continuation bit set, then end of string
    with pytest.raises(TypeError):
        encode_vlq(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        encode_vlq(True)  # type: ignore[arg-type]


def test_hand_computed_mappings_string():
    builder = SourceMapBuilder(file="out.js")
    builder.add_mapping(0, 0, "main.wh", 0, 0)
    builder.add_mapping(0, 10, "main.wh", 0, 5)
    builder.add_mapping(1, 0, "main.wh", 1, 0)
    built = builder.build()
    assert built["version"] == 3
    assert built["file"] == "out.js"
    assert built["sources"] == ["main.wh"]
    assert built["names"] == []
    assert built["mappings"] == "AAAA,UAAK;AACL"


def test_decode_mappings_round_trip():
    builder = SourceMapBuilder()
    builder.add_mapping(0, 0, "a.wh", 0, 0, name="main")
    builder.add_mapping(0, 4, "a.wh", 2, 3)
    builder.add_mapping(2, 1, "b.wh", 5, 9, name="helper")
    built = builder.build()
    decoded = decode_mappings(built["mappings"])
    assert decoded[0][0] == (0, 0, 0, 0, 0)
    assert decoded[0][1] == (4, 0, 2, 3)
    assert decoded[1] == []
    assert decoded[2][0] == (1, 1, 5, 9, 1)
    assert built["sources"] == ["a.wh", "b.wh"]
    assert built["names"] == ["main", "helper"]


def test_lookup_greatest_segment_at_or_before_column():
    builder = SourceMapBuilder()
    builder.add_mapping(0, 0, "a.wh", 10, 0)
    builder.add_mapping(0, 8, "a.wh", 10, 20)
    builder.add_mapping(1, 3, "a.wh", 11, 0)
    built = builder.build()
    assert lookup(built, 0, 0)["column"] == 0
    assert lookup(built, 0, 7)["column"] == 0
    assert lookup(built, 0, 8)["column"] == 20
    assert lookup(built, 0, 999)["line"] == 10
    assert lookup(built, 1, 2) is None  # before first segment on the line
    assert lookup(built, 1, 3)["line"] == 11
    assert lookup(built, 9, 0) is None  # line beyond map


def test_sparse_lines_and_sources_content():
    builder = SourceMapBuilder(source_root="/src")
    builder.add_mapping(2, 0, "deep/x.wh", 0, 0)
    built = builder.build(sources_content={"deep/x.wh": "fn x() {}\n"})
    assert built["mappings"].startswith(";;")
    assert built["sourceRoot"] == "/src"
    assert built["sourcesContent"] == ["fn x() {}\n"]


def test_duplicate_generated_position_rejected():
    builder = SourceMapBuilder()
    builder.add_mapping(0, 0, "a.wh", 0, 0)
    builder.add_mapping(0, 0, "a.wh", 1, 0)
    with pytest.raises(ValueError, match="duplicate"):
        builder.build()


def test_invalid_positions_rejected():
    builder = SourceMapBuilder()
    with pytest.raises(ValueError):
        builder.add_mapping(-1, 0, "a.wh", 0, 0)
    with pytest.raises(ValueError):
        builder.add_mapping(0, 0, "", 0, 0)
    with pytest.raises(ValueError):
        builder.add_mapping(0, 0, "a.wh", 0, -3)


def test_out_of_order_additions_build_identically():
    ordered = SourceMapBuilder()
    ordered.add_mapping(0, 0, "a.wh", 0, 0).add_mapping(0, 5, "a.wh", 0, 2).add_mapping(1, 0, "a.wh", 1, 0)
    shuffled = SourceMapBuilder()
    shuffled.add_mapping(1, 0, "a.wh", 1, 0).add_mapping(0, 5, "a.wh", 0, 2).add_mapping(0, 0, "a.wh", 0, 0)
    assert ordered.build()["mappings"] == shuffled.build()["mappings"]
