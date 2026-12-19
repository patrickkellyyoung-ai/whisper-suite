"""Static type checker & expected-vs-actual diagnostics for Whisper (.wh)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from whisper_lang.v2_ai.tensor_typecheck import (
    TensorTypeError, infer_tensor_binary, parse_tensor_annotation,
)


@dataclass(frozen=True)
class SourceSpan:
    line: int
    col: int
    end_col: Optional[int] = None


@dataclass(frozen=True)
class TypeDiagnostic:
    code: str
    expected: str
    actual: str
    message: str
    span: SourceSpan


@dataclass
class FunctionSig:
    params: List[Tuple[str, str]]
    return_type: str


class TypeEnv:
    """Scoped type environment for variables, functions, and struct members."""

    def __init__(self, parent: Optional["TypeEnv"] = None) -> None:
        self.parent = parent
        self.vars: Dict[str, str] = {}
        self.funcs: Dict[str, FunctionSig] = {}
        self.structs: Dict[str, Dict[str, str]] = {}
        self.current_return_type: Optional[str] = parent.current_return_type if parent else None

    def lookup_var(self, name: str) -> Optional[str]:
        if name in self.vars:
            return self.vars[name]
        return self.parent.lookup_var(name) if self.parent else None

    def lookup_func(self, name: str) -> Optional[FunctionSig]:
        if name in self.funcs:
            return self.funcs[name]
        return self.parent.lookup_func(name) if self.parent else None

    def lookup_struct(self, name: str) -> Optional[Dict[str, str]]:
        if name in self.structs:
            return self.structs[name]
        return self.parent.lookup_struct(name) if self.parent else None


class StaticTypeChecker:
    """Validates arithmetic, boolean conditions, assignments, calls, returns, and member access."""

    def __init__(self) -> None:
        self.diagnostics: List[TypeDiagnostic] = []

    def _error(
        self,
        code: str,
        expected: str,
        actual: str,
        message: str,
        span: SourceSpan,
    ) -> str:
        self.diagnostics.append(
            TypeDiagnostic(
                code=code,
                expected=expected,
                actual=actual,
                message=message,
                span=span,
            )
        )
        return "error"

    def check_program(self, stmts: Sequence[Dict[str, Any]], env: Optional[TypeEnv] = None) -> List[TypeDiagnostic]:
        root = env or TypeEnv()
        for stmt in stmts:
            self.check_stmt(stmt, root)
        return list(self.diagnostics)

    def check_stmt(self, stmt: Dict[str, Any], env: TypeEnv) -> None:
        kind = stmt["kind"]
        span = stmt.get("span", SourceSpan(1, 1))

        if kind == "let":
            name = stmt["name"]
            declared = stmt.get("type")
            val_type = self.check_expr(stmt["value"], env)
            if declared and val_type != "error" and val_type != declared:
                self._error(
                    "E_TYPE_MISMATCH",
                    expected=declared,
                    actual=val_type,
                    message=f"Cannot assign {val_type} to '{name}' of type {declared}",
                    span=span,
                )
            env.vars[name] = declared or val_type

        elif kind == "assign":
            name = stmt["name"]
            target_type = env.lookup_var(name)
            val_type = self.check_expr(stmt["value"], env)
            if target_type is None:
                self._error("E_UNBOUND_VAR", "defined variable", "undefined", f"Undefined variable '{name}'", span)
            elif val_type != "error" and val_type != target_type:
                self._error(
                    "E_TYPE_MISMATCH",
                    expected=target_type,
                    actual=val_type,
                    message=f"Cannot assign {val_type} to '{name}' of type {target_type}",
                    span=span,
                )

        elif kind == "if":
            cond_type = self.check_expr(stmt["cond"], env)
            if cond_type != "error" and cond_type != "bool":
                self._error(
                    "E_COND_NOT_BOOL",
                    expected="bool",
                    actual=cond_type,
                    message=f"if condition must be bool, got {cond_type}",
                    span=stmt["cond"].get("span", span),
                )
            then_env = TypeEnv(env)
            for s in stmt.get("then", []):
                self.check_stmt(s, then_env)
            else_env = TypeEnv(env)
            for s in stmt.get("else", []):
                self.check_stmt(s, else_env)

        elif kind == "while":
            cond_type = self.check_expr(stmt["cond"], env)
            if cond_type != "error" and cond_type != "bool":
                self._error(
                    "E_COND_NOT_BOOL",
                    expected="bool",
                    actual=cond_type,
                    message=f"while condition must be bool, got {cond_type}",
                    span=stmt["cond"].get("span", span),
                )
            body_env = TypeEnv(env)
            for s in stmt.get("body", []):
                self.check_stmt(s, body_env)

        elif kind == "fn":
            sig = FunctionSig(params=list(stmt.get("params", [])), return_type=stmt.get("return_type", "void"))
            env.funcs[stmt["name"]] = sig
            fn_env = TypeEnv(env)
            fn_env.current_return_type = sig.return_type
            for pname, ptype in sig.params:
                fn_env.vars[pname] = ptype
            for s in stmt.get("body", []):
                self.check_stmt(s, fn_env)

        elif kind == "return":
            expected_ret = env.current_return_type or "void"
            actual_ret = self.check_expr(stmt["value"], env) if stmt.get("value") is not None else "void"
            if actual_ret != "error" and actual_ret != expected_ret:
                self._error(
                    "E_RETURN_MISMATCH",
                    expected=expected_ret,
                    actual=actual_ret,
                    message=f"Return type mismatch: expected {expected_ret}, got {actual_ret}",
                    span=span,
                )

        elif kind == "expr":
            self.check_expr(stmt["expr"], env)

    def check_expr(self, expr: Dict[str, Any], env: TypeEnv) -> str:
        kind = expr["kind"]
        span = expr.get("span", SourceSpan(1, 1))

        if kind == "lit":
            return expr["type"]

        if kind == "var":
            t = env.lookup_var(expr["name"])
            if t is None:
                return self._error("E_UNBOUND_VAR", "defined variable", "undefined", f"Undefined variable '{expr['name']}'", span)
            return t

        if kind == "binop":
            op = expr["op"]
            lt = self.check_expr(expr["left"], env)
            rt = self.check_expr(expr["right"], env)
            if lt == "error" or rt == "error":
                return "error"
            if op in ("+", "-", "*", "/", "@") and (
                lt.startswith("tensor<") or rt.startswith("tensor<")
            ):
                left_tensor = parse_tensor_annotation(lt)
                right_tensor = parse_tensor_annotation(rt)
                if left_tensor is None or right_tensor is None:
                    return self._error(
                        "E_TENSOR_TYPE", "two tensor operands", f"{lt},{rt}",
                        f"Tensor operator {op!r} requires two tensor operands", span,
                    )
                try:
                    return str(infer_tensor_binary(op, left_tensor, right_tensor))
                except TensorTypeError as exc:
                    return self._error(
                        "E_TENSOR_SHAPE", "compatible tensor operands", f"{lt},{rt}",
                        str(exc), span,
                    )
            if op in ("+", "-", "*", "/", "%"):
                if lt not in ("int", "float") or rt not in ("int", "float"):
                    return self._error(
                        "E_ARITH_TYPE",
                        expected="int|float",
                        actual=f"{lt},{rt}",
                        message=f"Arithmetic '{op}' requires numeric operands, got {lt} and {rt}",
                        span=span,
                    )
                if lt != rt:
                    return self._error(
                        "E_ARITH_MISMATCH",
                        expected=lt,
                        actual=rt,
                        message=f"Mismatched numeric operands for '{op}': {lt} vs {rt}",
                        span=span,
                    )
                return lt
            if op in ("&&", "||"):
                if lt != "bool" or rt != "bool":
                    return self._error(
                        "E_BOOL_OP",
                        expected="bool",
                        actual=f"{lt},{rt}",
                        message=f"Logical '{op}' requires bool operands, got {lt} and {rt}",
                        span=span,
                    )
                return "bool"
            if op in ("==", "!=", "<", "<=", ">", ">="):
                if lt != rt:
                    return self._error(
                        "E_CMP_MISMATCH",
                        expected=lt,
                        actual=rt,
                        message=f"Cannot compare {lt} with {rt}",
                        span=span,
                    )
                return "bool"

        if kind == "call":
            sig = env.lookup_func(expr["callee"])
            if sig is None:
                return self._error("E_UNBOUND_FN", "defined function", "undefined", f"Undefined function '{expr['callee']}'", span)
            args = expr.get("args", [])
            if len(args) != len(sig.params):
                return self._error(
                    "E_ARITY",
                    expected=f"{len(sig.params)} args",
                    actual=f"{len(args)} args",
                    message=f"Function '{expr['callee']}' expects {len(sig.params)} args, got {len(args)}",
                    span=span,
                )
            for (pname, ptype), arg in zip(sig.params, args):
                at = self.check_expr(arg, env)
                if at != "error" and at != ptype:
                    self._error(
                        "E_ARG_TYPE",
                        expected=ptype,
                        actual=at,
                        message=f"Argument '{pname}' expects {ptype}, got {at}",
                        span=arg.get("span", span),
                    )
            return sig.return_type

        if kind == "member":
            obj_type = self.check_expr(expr["object"], env)
            if obj_type == "error":
                return "error"
            fields = env.lookup_struct(obj_type)
            if fields is None:
                return self._error(
                    "E_NO_MEMBERS",
                    expected="struct",
                    actual=obj_type,
                    message=f"Type '{obj_type}' has no member fields",
                    span=span,
                )
            field_name = expr["field"]
            if field_name not in fields:
                return self._error(
                    "E_UNKNOWN_FIELD",
                    expected=f"field of {obj_type}",
                    actual=field_name,
                    message=f"Struct '{obj_type}' has no field '{field_name}'",
                    span=span,
                )
            return fields[field_name]

        return "error"
