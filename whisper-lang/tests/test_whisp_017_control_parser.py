"""Tests for WHISP-017 (whisper_lang/frontend/control_parser.py)."""

import sys

sys.path.insert(0, r"C:\Users\Kelly\Desktop\Projects\whisper_lang")

from whisper_lang.frontend.control_parser import (
    BreakStmt,
    ContinueStmt,
    ForStmt,
    IfStmt,
    WhileStmt,
    parse_control_flow,
)


def test_nested_control_flow_parsing() -> None:
    src = (
        "for x in items:\n"
        "    if x == 0:\n"
        "        continue\n"
        "    elif x > 10:\n"
        "        break\n"
        "    else:\n"
        "        while x > 0:\n"
        "            x -= 1\n"
    )
    stmts = parse_control_flow(src)
    assert len(stmts) == 1
    loop = stmts[0]
    assert isinstance(loop, ForStmt)
    assert loop.var == "x"
    assert len(loop.body) == 1

    cond = loop.body[0]
    assert isinstance(cond, IfStmt)
    assert len(cond.branches) == 2
    assert isinstance(cond.branches[0][1][0], ContinueStmt)
    assert isinstance(cond.branches[1][1][0], BreakStmt)
    assert isinstance(cond.else_body[0], WhileStmt)


if __name__ == "__main__":
    test_nested_control_flow_parsing()
    print("WHISP-017 PASS: nested if/elif/else, for, while, break, continue parsed")