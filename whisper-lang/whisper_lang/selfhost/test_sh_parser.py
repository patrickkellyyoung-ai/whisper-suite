"""Structural parity checks for the self-hosted Whisper parser.

The production parser in ``selfhost/stmt_parser.wh`` accepts token maps and
returns tagged maps. These tests feed it tokens from the canonical lexer and
compare its tree to the canonical Python parser, ignoring source locations.
Only the grammar shared by both implementations is included in the fixtures.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from whisper_lang.frontend.lexer import KEYWORDS, tokenize
from whisper_lang.frontend import unified_parser as py_parser
from whisper_lang.vm.full_runtime import run_whisper_program

SELFHOST_SOURCE = ROOT / "selfhost" / "stmt_parser.wh"
PASS_TOKEN = "WHISP2_063_R2_OK"

FIXTURES = (
    "struct Hero { hp: i32, inventory: i32 }\nenum Action { Rest, Strike(i32) }\n"
    "fn heal(hero: Hero, amount: i32) -> Hero { let next_hp = hero.hp + amount; "
    "if amount > 0 { return hero; } else { return hero; } return hero; }\n",
    "struct Pair { left: i64, right: i64 }\n"
    "fn combine(a: i64, b: i64) -> i64 { let total = a * 2 + b; return total; }\n",
    "enum Result { Empty, Value(i32), Error(String) }\n"
    "fn keep(value: i32) -> i32 { return value; }\n",
)


def _load_selfhost_parser():
    """Interpret the committed .wh parser without calling its demo main."""
    source = SELFHOST_SOURCE.read_text(encoding="utf-8")
    _, _, env = run_whisper_program(
        source, source_path=SELFHOST_SOURCE.resolve(), call_main=False,
    )
    parser = env.get("parse_program")
    if not callable(parser):
        raise RuntimeError("stmt_parser.wh did not export parse_program")
    return parser


def _selfhost_tokens(source: str) -> list[dict[str, str]]:
    """Adapt canonical lexer tokens to the self-hosted parser's token contract."""
    result = []
    for token in tokenize(source):
        if token.kind == "EOF" or token.kind in {"NEWLINE", "INDENT", "DEDENT"}:
            kind = token.kind
        elif token.lexeme in KEYWORDS:
            kind = "KEYWORD"
        elif token.kind == "IDENT":
            kind = "IDENT"
        elif token.kind == "NUMBER":
            kind = "NUMBER"
        elif token.kind == "STRING":
            kind = "STRING"
        else:
            kind = "SYMBOL"
        result.append({"kind": kind, "value": token.lexeme})
    return result


def _expr_signature(source: str) -> Any:
    """Parse an expression with the canonical grammar and erase its spans."""
    module = py_parser.parse_module(f"fn __expr__() {{ return {source} }}")
    fn = module.items[0]
    return _python_node_signature(fn.body.body[0].value)


def _python_node_signature(node: Any) -> Any:
    if isinstance(node, py_parser.Module):
        return ("module", tuple(_python_node_signature(x) for x in node.items))
    if isinstance(node, py_parser.StructDecl):
        return ("struct", node.name, tuple((f.name, f.type) for f in node.fields))
    if isinstance(node, py_parser.EnumDecl):
        return ("enum", node.name, tuple((v.name, tuple(v.args)) for v in node.variants))
    if isinstance(node, py_parser.FnDecl):
        return ("function", node.name,
                tuple((p.name, p.type) for p in node.params), node.return_type,
                tuple(_python_node_signature(x) for x in node.body.body))
    if isinstance(node, py_parser.Let):
        return ("var_decl", node.name, node.mutable, node.type,
                None if node.value is None else _python_node_signature(node.value))
    if isinstance(node, py_parser.Return):
        return ("return", None if node.value is None else _python_node_signature(node.value))
    if isinstance(node, py_parser.If):
        return ("if", _python_node_signature(node.cond),
                tuple(_python_node_signature(x) for x in node.then.body),
                tuple(( _python_node_signature(c), tuple(_python_node_signature(x) for x in b.body))
                      for c, b in node.elifs),
                None if node.otherwise is None else tuple(
                    _python_node_signature(x) for x in node.otherwise.body))
    if isinstance(node, py_parser.Binary):
        return ("binary", node.op, _python_node_signature(node.left), _python_node_signature(node.right))
    if isinstance(node, py_parser.Unary):
        return ("unary", node.op, _python_node_signature(node.operand))
    if isinstance(node, py_parser.Name):
        return ("name", node.ident)
    if isinstance(node, py_parser.Literal):
        return ("literal", node.kind, node.value)
    if isinstance(node, py_parser.Attr):
        return ("attr", _python_node_signature(node.base), node.name)
    if isinstance(node, py_parser.Call):
        return ("call", _python_node_signature(node.func),
                tuple(_python_node_signature(x) for x in node.args))
    if isinstance(node, py_parser.Index):
        return ("index", _python_node_signature(node.base), _python_node_signature(node.index))
    if isinstance(node, py_parser.ListLit):
        return ("list", tuple(_python_node_signature(x) for x in node.items))
    if isinstance(node, py_parser.ExprStmt):
        return ("expression", _python_node_signature(node.expr))
    raise TypeError(f"unhandled canonical parser node: {type(node).__name__}")


def _selfhost_node_signature(node: dict[str, Any]) -> Any:
    kind = node["kind"]
    if kind == "struct":
        return ("struct", node["name"], tuple((f["name"], f["type"]) for f in node["fields"]))
    if kind == "enum":
        return ("enum", node["name"], tuple((v["name"], tuple(v["payload"])) for v in node["variants"]))
    if kind == "function":
        return ("function", node["name"],
                tuple((p["name"], p["type"] or None) for p in node["parameters"]),
                node["return_type"] or None,
                tuple(_selfhost_node_signature(x) for x in node["body"]))
    if kind == "var_decl":
        return ("var_decl", node["name"], node["mutable"], node["type"] or None,
                _expr_signature(node["value"]))
    if kind == "return":
        return ("return", None if not node["value"] else _expr_signature(node["value"]))
    if kind == "if":
        return ("if", _expr_signature(node["condition"]),
                tuple(_selfhost_node_signature(x) for x in node["body"]), (),
                tuple(_selfhost_node_signature(x) for x in node["else_body"]))
    raise TypeError(f"unhandled self-hosted parser node kind: {kind!r}")


@pytest.mark.parametrize("source", FIXTURES, ids=("nested-control-flow", "precedence-and-fields", "enum-payloads"))
def test_selfhosted_and_python_parser_trees_match(source: str) -> None:
    actual = _load_selfhost_parser()(_selfhost_tokens(source))
    expected = py_parser.parse_module(source)
    assert tuple(_selfhost_node_signature(x) for x in actual) == _python_node_signature(expected)[1]


def test_selfhosted_parser_rejects_malformed_declaration_like_python_parser() -> None:
    malformed = "fn broken() { let x = ; }"
    with pytest.raises((ValueError, SyntaxError)):
        _load_selfhost_parser()(_selfhost_tokens(malformed))
    with pytest.raises((ValueError, SyntaxError)):
        py_parser.parse_module(malformed)


def main() -> int:
    result = pytest.main([str(Path(__file__).resolve()), "-q", "-p", "no:cacheprovider", "-p", "no:tmpdir"])
    if result == 0:
        print(PASS_TOKEN)
    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
