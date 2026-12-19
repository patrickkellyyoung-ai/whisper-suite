"""Result-based INI and XML configuration parsers.

INI preserves key case, treats interpolation literally, and includes inherited
DEFAULT values in each section. XML preserves mixed text/tails and namespace
URIs in tag names; DTDs are rejected and nesting is capped.
"""
from __future__ import annotations

import sys

if __package__ in (None, ""):
    sys.path.pop(0)
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import configparser
import io
from pathlib import Path
import xml.etree.ElementTree as ET

from whisper_lang.stdlib.data_formats import err, from_value, to_value
from whisper_lang.stdlib.fs_v2 import write_atomic
from whisper_lang.vm.values import Int, Map, Result, Str

__all__ = ["ini_parse", "ini_emit", "ini_read_file", "ini_write_file", "xml_parse", "xml_read_file"]


class _FormatError(ValueError):
    pass


def _text(value, name="text") -> str:
    if isinstance(value, Str):
        return value.text
    if isinstance(value, str):
        return value
    raise _FormatError(f"{name} must be str or Str")


def _path(value) -> Path:
    text = str(value) if isinstance(value, Path) else _text(value, "path")
    if "\0" in text:
        raise _FormatError("path contains a NUL character")
    return Path(text)


def _parser() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    parser.optionxform = str
    return parser


def ini_parse(text) -> Result:
    try:
        parser = _parser()
        parser.read_string(_text(text).removeprefix("\ufeff"))
        data = {"DEFAULT": dict(parser.defaults())} if parser.defaults() else {}
        data.update({section: dict(parser.items(section, raw=True)) for section in parser.sections()})
        return Result(True, to_value(data))
    except _FormatError as exc:
        return err("ini_bad_type", str(exc))
    except configparser.Error as exc:
        return err("ini_syntax", str(exc), getattr(exc, "lineno", 0))


def _document(value) -> dict:
    if isinstance(value, Map):
        for key, section in value.items:
            if not isinstance(key, Str) or not isinstance(section, Map):
                raise _FormatError("INI must map string section names to string-keyed maps")
            if not all(isinstance(k, Str) and isinstance(v, Str) for k, v in section.items):
                raise _FormatError("INI keys and values must be strings")
            if len({k.text for k, _ in section.items}) != len(section.items):
                raise _FormatError("duplicate INI keys")
        if len({key.text for key, _ in value.items}) != len(value.items):
            raise _FormatError("duplicate INI sections")
        value = from_value(value)
    if not isinstance(value, dict):
        raise _FormatError("INI must be a dict or Whisper Map")
    for name, section in value.items():
        if not isinstance(name, str) or not name or any(c in name for c in "\r\n[]"):
            raise _FormatError("invalid INI section name")
        if not isinstance(section, dict):
            raise _FormatError("INI sections must be dicts")
        for key, item in section.items():
            if (not isinstance(key, str) or not key or key != key.strip()
                    or key.startswith(("#", ";", "[")) or any(c in key for c in "\r\n=:")):
                raise _FormatError("invalid INI option name")
            if not isinstance(item, str):
                raise _FormatError("INI values must be strings")
    return value


def ini_emit(value) -> Result:
    try:
        parser = _parser()
        parser.read_dict(_document(value))
        output = io.StringIO()
        parser.write(output)
        return Result(True, Str(output.getvalue()))
    except _FormatError as exc:
        return err("ini_bad_value", str(exc))
    except configparser.Error as exc:
        return err("ini_syntax", str(exc))


class _XmlBuilder(ET.TreeBuilder):
    def __init__(self, max_depth):
        super().__init__()
        self.depth = 0
        self.max_depth = max_depth

    def start(self, tag, attrs):
        self.depth += 1
        if self.depth > self.max_depth:
            raise _FormatError(f"XML nesting exceeds max_depth={self.max_depth}")
        return super().start(tag, attrs)

    def end(self, tag):
        result = super().end(tag)
        self.depth -= 1
        return result

    def doctype(self, name, pubid, system):
        raise _FormatError("XML DTD declarations are not supported")


def _tree(element) -> dict:
    return {"tag": element.tag, "attributes": dict(element.attrib),
            "text": element.text or "", "tail": element.tail or "",
            "children": [_tree(child) for child in element]}


def xml_parse(text, max_depth=64) -> Result:
    try:
        if isinstance(max_depth, Int):
            max_depth = max_depth.n
        if isinstance(max_depth, bool) or not isinstance(max_depth, int) or not 1 <= max_depth <= 128:
            raise _FormatError("max_depth must be an integer from 1 to 128")
        parser = ET.XMLParser(target=_XmlBuilder(max_depth))
        root = ET.fromstring(_text(text), parser=parser)
        return Result(True, to_value(_tree(root)))
    except _FormatError as exc:
        return err("xml_bad_value", str(exc))
    except ET.ParseError as exc:
        line, column = exc.position
        return err("xml_syntax", str(exc), line, column + 1)
    except UnicodeError as exc:
        return err("xml_bad_value", str(exc))


def _read_file(path, parse) -> Result:
    try:
        return parse(_path(path).read_text(encoding="utf-8"))
    except _FormatError as exc:
        return err("config_bad_path", str(exc))
    except (OSError, UnicodeError) as exc:
        return err("config_io", str(exc))


def ini_read_file(path) -> Result:
    return _read_file(path, ini_parse)


def xml_read_file(path, max_depth=64) -> Result:
    return _read_file(path, lambda text: xml_parse(text, max_depth))


def ini_write_file(path, value) -> Result:
    emitted = ini_emit(value)
    if not emitted.ok:
        return emitted
    try:
        result = write_atomic(_path(path), emitted.value.text)
        if result.is_err():
            return err("config_io", result.error.message)
        return Result(True, Int(result.value))
    except _FormatError as exc:
        return err("config_bad_path", str(exc))
    except UnicodeError as exc:
        return err("config_io", str(exc))


EXPORTS = {name: globals()[name] for name in __all__}


def main() -> int:
    import pytest
    root = Path(__file__).resolve().parents[2]
    result = pytest.main([str(root / "tests" / "v02" / "test_whisp_328_config_formats.py"), "-q"])
    if result == 0:
        print("WHISP328_CONFIG_FORMATS_OK")
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
