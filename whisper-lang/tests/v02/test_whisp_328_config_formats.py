"""Real INI and XML fixtures, file round trips, and explicit malformed-input errors."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.stdlib import config_formats as config
from whisper_lang.stdlib.data_formats import from_value, to_value


def good(result):
    assert result.ok, result
    return from_value(result.value)


def test_ini_case_defaults_literal_interpolation_and_multiline():
    source = "\ufeff[DEFAULT]\nMode = safe\n[app]\nName = Studio\nURL = https://x/%(raw)s\nText = first\n    second\n"
    assert good(config.ini_parse(source)) == {
        "DEFAULT": {"Mode": "safe"},
        "app": {"Mode": "safe", "Name": "Studio", "URL": "https://x/%(raw)s", "Text": "first\nsecond"}}


def test_ini_emit_and_actual_atomic_file_round_trip(tmp_path):
    data = {"DEFAULT": {"Mode": "safe"}, "app": {"Name": "Whisper", "Text": "first\nsecond"}}
    emitted = config.ini_emit(to_value(data))
    expected = good(config.ini_parse(good(emitted)))
    path = tmp_path / "nested" / "app.ini"
    assert good(config.ini_write_file(path, to_value(data))) == len(path.read_bytes())
    assert good(config.ini_read_file(path)) == expected
    original = path.read_bytes()
    assert not config.ini_write_file(path, {"bad\nsection": {"x": "y"}}).ok
    assert path.read_bytes() == original


def test_ini_rejects_duplicates_bad_shapes_and_injection():
    for source in ("[a]\nx=1\nx=2\n", "[a]\n[a]\n", "x=1\n"):
        error = config.ini_parse(source)
        assert not error.ok and from_value(error.value)["code"] == "ini_syntax"
    for data in (None, {"a": {"x": 1}}, {"a": {"x=y": "z"}}, {"a\n[b]": {"x": "z"}}):
        assert not config.ini_emit(data).ok
    assert good(config.ini_parse("")) == {}


def test_xml_preserves_tree_namespaces_attributes_and_mixed_text():
    source = '<root xmlns="urn:whisper" id="7">before<item key="x">A &amp; B</item>after<item/>end</root>'
    tree = good(config.xml_parse(source))
    assert tree["tag"] == "{urn:whisper}root" and tree["attributes"] == {"id": "7"}
    assert tree["text"] == "before"
    assert tree["children"] == [
        {"tag": "{urn:whisper}item", "attributes": {"key": "x"}, "text": "A & B", "tail": "after", "children": []},
        {"tag": "{urn:whisper}item", "attributes": {}, "text": "", "tail": "end", "children": []}]


def test_xml_actual_file_and_malformed_error_location(tmp_path):
    path = tmp_path / "config.xml"
    path.write_text("<r><child>real</child></r>", encoding="utf-8")
    assert good(config.xml_read_file(path))["children"][0]["text"] == "real"
    result = config.xml_parse("<r>\n<child></r>")
    error = from_value(result.value)
    assert not result.ok and error["code"] == "xml_syntax" and error["line"] == 2 and error["column"] > 0
    assert not config.xml_read_file(tmp_path / "missing.xml").ok
    assert not config.ini_read_file(7).ok
    assert not config.ini_read_file(Path("bad\0name")).ok
    assert not config.xml_parse("<r>\ud800</r>").ok


def test_xml_rejects_dtd_and_depth_but_accepts_literal_cdata():
    for source in ('<!DOCTYPE r [<!ENTITY e "expanded">]><r>&e;</r>',
                   '<!DOCTYPE r SYSTEM "file:///unread"><r/>'):
        result = config.xml_parse(source)
        assert not result.ok and "DTD" in from_value(result.value)["message"]
    assert good(config.xml_parse("<r><![CDATA[<!DOCTYPE literal>]]></r>"))["text"] == "<!DOCTYPE literal>"
    assert config.xml_parse("<r><c/></r>", max_depth=2).ok
    assert not config.xml_parse("<r><c/></r>", max_depth=1).ok
    assert not config.xml_parse("<r/>", max_depth=True).ok
