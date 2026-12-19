"""WHISP-016: Test statement parser preserves mutability and optional type annotations."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt, parse_statement


def test_stmt_parser_let_var_and_compound() -> None:
    s1 = parse_statement("let x: int = 42")
    assert isinstance(s1, VarDeclStmt) and s1.name == "x" and not s1.mutable and s1.type_annotation == "int"

    s2 = parse_statement("y = 10")
    assert isinstance(s2, VarDeclStmt) and s2.name == "y" and not s2.mutable and s2.type_annotation is None

    s3 = parse_statement("var count: i64 = 0")
    assert isinstance(s3, VarDeclStmt) and s3.name == "count" and s3.mutable and s3.type_annotation == "i64"

    s4 = parse_statement("count += 1")
    assert isinstance(s4, AssignStmt) and s4.target == "count" and s4.op == "+=" and s4.value_expr == "1"

    s5 = parse_statement("count -= 2")
    assert isinstance(s5, AssignStmt) and s5.op == "-=" and s5.value_expr == "2"


if __name__ == "__main__":
    test_stmt_parser_let_var_and_compound()
    print("WHISP-016 PASS: stmt_parser preserved mutability, type annotations, and compound assignments.")
