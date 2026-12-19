"""Canonical-AST local borrow analysis with conservative last-use lifetimes.

Straight-line references expire after their last use; branches and loops retain
outer references needed on another path/iteration. References cannot escape,
be copied/rebound, or be reborrowed in this subset. v0.1 loan rules are reused.
"""
from __future__ import annotations

import sys
if __name__ == "__main__":
    sys.path.pop(0)

from dataclasses import fields
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from whisper_lang.frontend import unified_parser as ast
from whisper_lang.frontend.ast_nodes import Span
from whisper_lang.sema.borrows import BorrowChecker, BorrowError, Loan


def _span(node: ast.Node) -> Span:
    value = node.span
    return Span(value.start, value.end, value.line, value.col)


def _names(node) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.ident}
    if isinstance(node, ast.Node):
        return set().union(*(_names(getattr(node, field.name)) for field in fields(node)))
    if isinstance(node, (list, tuple)):
        return set().union(*(_names(item) for item in node))
    return set()


class BorrowCheckerV2(BorrowChecker):
    def __init__(self):
        super().__init__()
        self._named: list[tuple[str, Loan]] = []
        self.diagnostics: list[BorrowError] = []

    def _expire(self, live: set[str]) -> None:
        remaining = []
        for name, loan in self._named:
            if loan.id not in self._loans:
                continue
            if name not in live:
                self.release(loan)
            else:
                remaining.append((name, loan))
        self._named = remaining

    def _reference(self, node: ast.Name) -> bool:
        symbol = self._resolve(node.ident, _span(node))
        return id(symbol) in self._references

    def _no_escape(self, node) -> None:
        if isinstance(node, ast.Name):
            if self._reference(node):
                raise BorrowError("REFERENCE_ESCAPE", "local references cannot be copied, stored, passed or returned", _span(node))
        elif isinstance(node, ast.Unary) and node.op == "*":
            return
        elif isinstance(node, ast.Call):
            for argument in node.args:
                self._no_escape(argument)
        elif isinstance(node, ast.Node):
            for field in fields(node):
                self._no_escape(getattr(node, field.name))
        elif isinstance(node, (list, tuple)):
            for item in node:
                self._no_escape(item)

    def _expression(self, node) -> None:
        if node is None or isinstance(node, ast.Literal):
            return
        if isinstance(node, ast.Name):
            if self._reference(node):
                self.access_reference(node.ident, span=_span(node))
            else:
                self.read(node.ident, span=_span(node))
        elif isinstance(node, ast.Unary):
            if node.op in ("&", "&mut"):
                raise BorrowError("BORROW_POSITION", "borrow expressions require a local reference declaration", _span(node))
            if node.op == "*":
                if not isinstance(node.operand, ast.Name):
                    raise BorrowError("BORROW_TARGET", "dereference must name a local reference", _span(node))
                self.access_reference(node.operand.ident, span=_span(node))
            else:
                self._expression(node.operand)
        elif isinstance(node, ast.Binary):
            self._expression(node.left)
            self._expression(node.right)
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise BorrowError("UNSUPPORTED_SYNTAX", "method/indirect calls require interprocedural borrow analysis", _span(node))
            for argument in node.args:
                self._no_escape(argument)
                self._expression(argument)
        elif isinstance(node, ast.Attr):
            self._expression(node.base)
        elif isinstance(node, ast.Index):
            self._expression(node.base)
            self._expression(node.index)
        elif isinstance(node, ast.ListLit):
            for item in node.items:
                self._no_escape(item)
                self._expression(item)
        else:
            raise BorrowError("UNSUPPORTED_SYNTAX", f"unsupported borrow-analysis expression: {type(node).__name__}", _span(node))

    def _statement(self, node, live: set[str]) -> None:
        if isinstance(node, ast.Let):
            if isinstance(node.value, ast.Unary) and node.value.op in ("&", "&mut"):
                if not isinstance(node.value.operand, ast.Name):
                    raise BorrowError("BORROW_TARGET", "borrow must target a local binding", _span(node.value))
                loan = self.borrow(node.value.operand.ident, mutable=node.value.op == "&mut",
                                   reference=node.name, span=_span(node.value))
                self._named.append((node.name, loan))
            else:
                self._no_escape(node.value)
                self._expression(node.value)
                self.declare(node.name, mutable=node.mutable, span=_span(node))
        elif isinstance(node, ast.Assign):
            self._no_escape(node.value)
            self._expression(node.value)
            if isinstance(node.target, ast.Name):
                self.assign(node.target.ident, span=_span(node.target))
            elif (isinstance(node.target, ast.Unary) and node.target.op == "*"
                  and isinstance(node.target.operand, ast.Name)):
                self.access_reference(node.target.operand.ident, write=True, span=_span(node.target))
            else:
                raise BorrowError("UNSUPPORTED_SYNTAX", "assignment target must be a local binding or reference", _span(node))
        elif isinstance(node, ast.ExprStmt):
            self._expression(node.expr)
        elif isinstance(node, ast.Return):
            self._no_escape(node.value)
            self._expression(node.value)
        elif isinstance(node, ast.If):
            self._expression(node.cond)
            paths = [node.then, *[block for _condition, block in node.elifs], node.otherwise]
            path_live = live | _names(paths) | _names(node.elifs)
            self._block(node.then, path_live)
            for condition, block in node.elifs:
                self._expression(condition)
                self._block(block, path_live)
            if node.otherwise is not None:
                self._block(node.otherwise, path_live)
        elif isinstance(node, ast.While):
            self._expression(node.cond)
            self._block(node.body, live | _names(node))
        elif isinstance(node, ast.For):
            self._expression(node.iterable)
            with self.scope():
                self.declare(node.var, span=_span(node))
                self._block(node.body, live | _names(node))
        elif isinstance(node, (ast.Break, ast.Continue)):
            return
        elif isinstance(node, (ast.StructDecl, ast.EnumDecl, ast.Import, ast.PyImport)):
            return
        else:
            raise BorrowError("UNSUPPORTED_SYNTAX", f"unsupported borrow-analysis statement: {type(node).__name__}", _span(node))

    def _block(self, block: ast.Block, live_out: set[str], *, scoped: bool = True) -> None:
        if scoped:
            self.enter_scope()
        try:
            suffix = [set(live_out) for _ in range(len(block.body) + 1)]
            for index in range(len(block.body) - 1, -1, -1):
                suffix[index] |= suffix[index + 1] | _names(block.body[index])
            self._expire(suffix[0])
            for index, statement in enumerate(block.body):
                try:
                    self._statement(statement, suffix[index + 1])
                except BorrowError as exc:
                    self.diagnostics.append(exc)
                self._expire(suffix[index + 1])
        finally:
            if scoped:
                self.leave_scope()

    def check_source(self, source: str) -> list[BorrowError]:
        if self.symbols.current.symbols or self._depth or self.diagnostics:
            raise BorrowError("DIRTY_CHECKER", "source checking requires a fresh checker")
        module = ast.parse_module(source)
        statements = []
        for item in module.items:
            if isinstance(item, ast.FnDecl):
                checker = BorrowCheckerV2()
                for parameter in item.params:
                    if parameter.type and "&" in parameter.type:
                        checker.diagnostics.append(BorrowError(
                            "BORROW_PARAMETER", "borrowed parameters require interprocedural lifetime analysis", _span(parameter)))
                    checker.declare(parameter.name, span=_span(parameter))
                checker._block(item.body, set(), scoped=False)
                self.diagnostics.extend(checker.diagnostics)
            else:
                statements.append(item)
        self._block(ast.Block(module.span, statements), set(), scoped=False)
        return list(self.diagnostics)


def check_source(source: str) -> list[BorrowError]:
    return BorrowCheckerV2().check_source(source)


def main() -> int:
    import pytest

    root = Path(__file__).resolve().parents[2]
    rc = pytest.main([str(root / "tests" / "v02" / "test_whisp_227_borrows_v2.py"),
                      str(root / "tests" / "test_whisp_041_borrows.py"), "-q"])
    if rc == 0:
        print("WHISP227_BORROWS_V2_OK")
    return int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
