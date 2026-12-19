"""WHISP-019: Module parser acceptance test."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.module_parser import ModuleAST, parse_module  # noqa: E402


def test_parse_import():
    src = 'import "std"'
    mod = parse_module(src)
    assert mod.imports == ["std"]


def test_parse_from_import():
    src = 'from "std" import "io"'
    mod = parse_module(src)
    assert mod.from_imports == [{"module": "std", "name": "io"}]


def test_parse_pyimport():
    src = 'pyimport "os"'
    mod = parse_module(src)
    assert "os" in mod.pyimports


def test_parse_pyimport_with_alias():
    src = 'pyimport "os" as "sys"'
    mod = parse_module(src)
    assert "os as sys" in mod.pyimports


def test_parse_pub_struct():
    src = """pub struct Point:
    x: Int
    y: Int"""
    mod = parse_module(src)
    # Should not crash


def test_parse_multiple_imports():
    src = '''import "std"
from "std" import "io"
pyimport "os"'''
    mod = parse_module(src)
    assert mod.imports == ["std"]
    assert mod.from_imports == [{"module": "std", "name": "io"}]
    assert "os" in mod.pyimports


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
