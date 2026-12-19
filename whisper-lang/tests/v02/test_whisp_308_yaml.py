"""Acceptance tests for WHISP-308: ``std.yaml`` parser & emitter.

Run with ``pytest tests/v02/test_whisp_308_yaml.py`` (real execution, no stubs).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.stdlib.yaml_lib import (  # noqa: E402
    from_value,
    to_value,
    yaml_emit,
    yaml_parse,
    yaml_parse_all,
    yaml_read_file,
    yaml_write_file,
)
from whisper_lang.vm.values import Bool, Float, Int, List, Map, Option, Str, wmap  # noqa: E402

CONFIG = """\
# Billing service configuration
service:
  name: "billing-api"
  port: 8080
  debug: false
  ratio: 0.75
  tags: [http, "json api", v2]
  owners:
    - name: Kelly
      role: lead
    - name: Mira
      role: build
  limits:
    cpu: 2
    memory_mb: 1024
  empty_map: {}
  empty_list: []
  nothing: null
  note: 'it''s quoted'
database:
  host: db.internal
  ports:
    - 5432
    - 5433
  replica: yes
banner: |
  line one
  line two
notes: >-
  folded text
  continues here
"""


def test_nested_config_parses_to_runtime_values():
    parsed = yaml_parse(CONFIG)
    assert parsed.ok, parsed.value
    doc = from_value(parsed.value)
    assert doc["service"]["name"] == "billing-api"
    assert doc["service"]["port"] == 8080
    assert doc["service"]["debug"] is False
    assert doc["service"]["ratio"] == 0.75
    assert doc["service"]["tags"] == ["http", "json api", "v2"]
    assert doc["service"]["owners"] == [
        {"name": "Kelly", "role": "lead"},
        {"name": "Mira", "role": "build"},
    ]
    assert doc["service"]["limits"] == {"cpu": 2, "memory_mb": 1024}
    assert doc["service"]["empty_map"] == {}
    assert doc["service"]["empty_list"] == []
    assert doc["service"]["nothing"] is None
    assert doc["service"]["note"] == "it's quoted"
    assert doc["database"]["ports"] == [5432, 5433]
    assert doc["database"]["replica"] is True
    assert doc["banner"] == "line one\nline two\n"
    assert doc["notes"] == "folded text continues here"


def test_parse_types_are_whisper_values():
    value = yaml_parse("port: 8080\nratio: 0.5\non: true\nnothing: ~\nname: x\n").value
    by_key = dict(value.items)
    assert by_key[Str("port")] == Int(8080)
    assert by_key[Str("ratio")] == Float(0.5)
    assert by_key[Str("on")] == Bool(True)
    assert by_key[Str("nothing")] == Option(None)
    assert by_key[Str("name")] == Str("x")


def test_comments_are_dropped_but_hash_inside_quotes_survives():
    text = (
        "# leading comment\n"
        "url: \"http://x/y#frag\"  # trailing comment\n"
        "raw: a#b\n"
        "  # indented comment\n"
        "tail: done\n"
    )
    doc = from_value(yaml_parse(text).value)
    assert doc == {"url": "http://x/y#frag", "raw": "a#b", "tail": "done"}


def test_round_trip_through_emit_preserves_values():
    tricky = ["", " lead", "trail ", "a: b", "# hash", "true", "null", "123", "1.5",
              "- dash", "multi\nline", "quote\"and'apos", "[not, flow]", "yes", ".inf"]
    original = wmap([
        (Str("scalars"), List(tuple(Str(text) for text in tricky))),
        (Str("numbers"), List((Int(0), Int(-17), Int(2 ** 40), Float(1.0), Float(-0.25),
                               Float(1e20)))),
        (Str("flags"), List((Bool(True), Bool(False), Option(None)))),
        (Str("nested"), wmap([
            (Str("list"), List(tuple(wmap([(Str("k"), Int(n))]) for n in range(3)))),
            (Str("map"), wmap([(Str("deep"), List((List((Int(1), Int(2))),)))])),
            (Str("empty"), List((Map(()), List(())))),
        ])),
        (Str("a: b"), Str("odd key")),
    ])
    emitted = yaml_emit(original)
    assert emitted.ok, emitted.value
    assert "true" in emitted.value.text
    reparsed = yaml_parse(emitted.value.text)
    assert reparsed.ok, reparsed.value
    assert reparsed.value == original
    # emitted twice is byte identical (deterministic)
    assert yaml_emit(reparsed.value).value.text == emitted.value.text


def test_round_trip_config_document():
    first = yaml_parse(CONFIG)
    assert first.ok
    text = yaml_emit(first.value).value.text
    second = yaml_parse(text)
    assert second.ok, second.value
    assert second.value == first.value


def test_block_scalar_chomping_and_folding():
    text = (
        "clip: |\n"
        "  a\n"
        "  b\n"
        "strip: |-\n"
        "  a\n"
        "  b\n"
        "keep: |+\n"
        "  a\n"
        "\n"
        "folded: >\n"
        "  one\n"
        "  two\n"
        "\n"
        "  three\n"
    )
    doc = from_value(yaml_parse(text).value)
    assert doc["clip"] == "a\nb\n"
    assert doc["strip"] == "a\nb"
    assert doc["keep"] == "a\n\n"
    assert doc["folded"] == "one two\nthree\n"


def test_flow_collections_and_compact_list_items():
    doc = from_value(yaml_parse(
        "matrix: [[1, 2], [3, 4]]\n"
        "meta: {name: x, tags: [a, b], inner: {n: 2}}\n"
        "rows:\n"
        "  - id: 1\n"
        "    values: [10, 20]\n"
        "  - id: 2\n"
        "    values: []\n"
    ).value)
    assert doc["matrix"] == [[1, 2], [3, 4]]
    assert doc["meta"] == {"name": "x", "tags": ["a", "b"], "inner": {"n": 2}}
    assert doc["rows"] == [{"id": 1, "values": [10, 20]}, {"id": 2, "values": []}]


def test_sequence_may_sit_at_key_indent():
    doc = from_value(yaml_parse("ports:\n- 1\n- 2\n").value)
    assert doc == {"ports": [1, 2]}


def test_multi_document_stream():
    parsed = yaml_parse_all("---\na: 1\n---\nb: [2, 3]\n...\n")
    assert parsed.ok
    docs = [from_value(item) for item in parsed.value.items]
    assert docs == [{"a": 1}, {"b": [2, 3]}]
    assert yaml_parse("---\nonly: 1\n").value == yaml_parse_all("---\nonly: 1\n").value.items[0]


def test_errors_carry_code_and_location():
    duplicate = yaml_parse("a: 1\na: 2\n")
    assert not duplicate.ok
    assert from_value(duplicate.value)["code"] == "duplicate"
    assert from_value(duplicate.value)["line"] == 2

    bad_indent = yaml_parse("a: 1\n  b: 2\n")
    assert not bad_indent.ok and from_value(bad_indent.value)["code"] == "indent"

    tab = yaml_parse("\tkey: value\n")
    assert not tab.ok and from_value(tab.value)["code"] == "indent"

    quote = yaml_parse('a: "unterminated\n')
    assert not quote.ok and from_value(quote.value)["code"] == "quote"

    trailing = yaml_parse('a: "x" junk\n')
    assert not trailing.ok and from_value(trailing.value)["code"] == "syntax"

    anchor = yaml_parse("a: &anchor 1\n")
    assert not anchor.ok and from_value(anchor.value)["code"] == "unsupported"


def test_root_empty_containers_round_trip():
    for value in (List(()), Map(())):
        emitted = yaml_emit(value)
        assert emitted.ok
        assert yaml_parse(emitted.value.text).value == value
    assert yaml_emit(List(())).value.text == "[]\n"
    assert yaml_emit(Map(())).value.text == "{}\n"


def test_nesting_depth_is_bounded():
    deep = "a: " + "[" * 70 + "]" * 70 + "\n"
    parsed = yaml_parse(deep)
    assert not parsed.ok and from_value(parsed.value)["code"] == "depth"
    shallow = "a: " + "[" * 10 + "]" * 10 + "\n"
    assert yaml_parse(shallow).ok


def test_emit_quotes_ambiguous_strings():
    emitted = yaml_emit(List((Str("true"), Str("123"), Str(""), Str("yes"), Str("plain"))))
    assert emitted.ok
    lines = emitted.value.text.strip().split("\n")
    assert lines == ['- "true"', '- "123"', '- ""', '- "yes"', "- plain"]


def test_emit_rejects_unrepresentable_values():
    bad = yaml_emit(Map(((Int(1), Str("x")),)))
    assert not bad.ok and from_value(bad.value)["code"] == "unsupported"
    assert not yaml_emit(Str("x"), indent=0).ok


def test_file_round_trip_and_python_values(tmp_path):
    target = tmp_path / "service.yaml"
    value = to_value({"app": {"name": "pipeline", "workers": 4, "enabled": True},
                      "hosts": ["a", "b"], "missing": None})
    written = yaml_write_file(target, value)
    assert written.ok, written.value
    loaded = yaml_read_file(target)
    assert loaded.ok, loaded.value
    assert from_value(loaded.value) == {"app": {"name": "pipeline", "workers": 4, "enabled": True},
                                        "hosts": ["a", "b"], "missing": None}
    assert from_value(to_value([1, "two", 3.5, False, None])) == [1, "two", 3.5, False, None]
    missing = yaml_read_file(tmp_path / "absent.yaml")
    assert not missing.ok and from_value(missing.value)["code"] == "io"


def main() -> None:
    test_nested_config_parses_to_runtime_values()
    test_parse_types_are_whisper_values()
    test_comments_are_dropped_but_hash_inside_quotes_survives()
    test_round_trip_through_emit_preserves_values()
    test_round_trip_config_document()
    test_block_scalar_chomping_and_folding()
    test_flow_collections_and_compact_list_items()
    test_sequence_may_sit_at_key_indent()
    test_multi_document_stream()
    test_errors_carry_code_and_location()
    test_root_empty_containers_round_trip()
    test_nesting_depth_is_bounded()
    test_emit_quotes_ambiguous_strings()
    test_emit_rejects_unrepresentable_values()
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        test_file_round_trip_and_python_values(Path(folder))
    print("WHISP-308 YAML TESTS PASSED (15 tests)")


if __name__ == "__main__":
    main()
