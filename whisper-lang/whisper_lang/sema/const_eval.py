"""WHISP-222: Compile-time `const` evaluation & `static_assert`."""

from __future__ import annotations

import ast
import operator
from typing import Any, Dict


class ConstEvalError(ValueError):
    """Raised when a const expression is non-pure or invalid."""


class StaticAssertError(AssertionError):
    """Raised when a compile-time static_assert fails."""


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


class ConstEvaluator:
    """Safely evaluates pure `const` expressions and `static_assert` statements."""

    def __init__(self) -> None:
        self.consts: Dict[str, Any] = {}

    def define_const(self, name: str, expr: str) -> Any:
        val = self.eval_expr(expr)
        self.consts[name] = val
        return val

    def static_assert(self, expr: str, message: str = "") -> None:
        if not bool(self.eval_expr(expr)):
            raise StaticAssertError(message or f"static_assert failed: {expr}")

    def eval_expr(self, expr: str) -> Any:
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise ConstEvalError(f"Invalid const expression: {expr}") from exc
        return self._eval_node(tree.body)

    def _eval_node(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.consts:
                return self.consts[node.id]
            raise ConstEvalError(f"Non-const or undefined identifier: {node.id}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            val = self._eval_node(node.operand)
            if isinstance(node.op, ast.USub):
                return -val
            if isinstance(node.op, ast.UAdd):
                return +val
            return not val
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](self._eval_node(node.left), self._eval_node(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_OPS:
                return _CMP_OPS[op_type](self._eval_node(node.left), self._eval_node(node.comparators[0]))
        raise ConstEvalError(f"Unsupported const AST node: {type(node).__name__}")
