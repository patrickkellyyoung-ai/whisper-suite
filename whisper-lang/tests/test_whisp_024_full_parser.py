"""WHISP-024: Test unified Whisper parser on complete multi-function .wh programs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.parser import ReturnStmt, parse_program
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt


def test_full_program_parser() -> None:
    src = """
type Point:
    x: int
    y: int

fn add(a: int, b: int) -> int:
    let res = a + b
    return res

fn main() -> int:
    var total = 0
    total += add(2, 3)
    return total
"""
    mod = parse_program(src)
    assert len(mod.structs) == 1 and mod.structs[0].name == "Point"
    assert len(mod.functions) == 2
    assert mod.functions[0].name == "add"
    assert isinstance(mod.functions[0].body[0], VarDeclStmt)
    assert isinstance(mod.functions[0].body[1], ReturnStmt)
    assert mod.functions[1].name == "main"
    assert isinstance(mod.functions[1].body[1], AssignStmt)


if __name__ == "__main__":
    test_full_program_parser()
    print("WHISP-024 PASS: Unified Whisper parser parsed multi-function .wh program.")
