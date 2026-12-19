"""WHISP-020: Test structs (`type`) & methods (`impl`) parser."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.struct_parser import parse_struct_and_impl


def test_struct_and_methods_parser() -> None:
    src = """
type Person:
    name: str
    age: int

impl Person:
    fn greet(self) -> str:
        return self.name
"""
    structs = parse_struct_and_impl(src)
    assert "Person" in structs
    p = structs["Person"]
    assert len(p.fields) == 2
    assert p.fields[0].name == "name" and p.fields[0].type_name == "str"
    assert p.fields[1].name == "age" and p.fields[1].type_name == "int"
    assert len(p.methods) == 1
    assert p.methods[0].name == "greet"
    assert p.methods[0].params == ["self"]
    assert p.methods[0].return_type == "str"
    assert p.methods[0].body_lines == ["return self.name"]


if __name__ == "__main__":
    test_struct_and_methods_parser()
    print("WHISP-020 PASS: struct_parser produced complete StructDecl & MethodDecl ASTs.")
