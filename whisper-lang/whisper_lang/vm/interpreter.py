"""WHISP-059: Whisper Tree/IR Interpreter & expression evaluator."""

from __future__ import annotations

from typing import Any, Dict

from whisper_lang.frontend.parser import ExprStmt, FnDef, ImportStmt, ModuleAST, ReturnStmt, parse_program
from whisper_lang.frontend.stmt_parser import AssignStmt, VarDeclStmt
from whisper_lang.stdlib.registry import DEFAULT_STDLIB


class _ReturnSignal(Exception):
    def __init__(self, value: Any) -> None:
        self.value = value


class WhisperInterpreter:
    """Executes Whisper `ModuleAST` programs with functions, recursion, and expressions."""

    def __init__(self, module: ModuleAST, *, stdlib=DEFAULT_STDLIB) -> None:
        self.module = module
        self.functions: Dict[str, FnDef] = {fn.name: fn for fn in module.functions}
        self.globals: Dict[str, Any] = {}
        self.stdlib = stdlib
        for stmt in module.statements:
            if isinstance(stmt, ImportStmt):
                self._apply_import(stmt, self.globals)

    def _apply_import(self, stmt: ImportStmt, env: Dict[str, Any]) -> None:
        if stmt.names:
            self.stdlib.import_names(stmt.module, list(stmt.names), env)
        else:
            self.stdlib.import_into(stmt.module, env, stmt.alias)

    def eval_expr(self, expr: str, env: Dict[str, Any]) -> Any:
        scope = dict(self.globals)
        scope.update(env)
        for fn_name in self.functions:
            scope[fn_name] = lambda *args, _n=fn_name: self.call(_n, list(args))
        return eval(expr, scope)

    def call(self, fn_name: str, args: list[Any]) -> Any:
        fn = self.functions[fn_name]
        local_env: Dict[str, Any] = {}
        for p, val in zip(fn.params, args):
            pname = p.split(":", 1)[0].strip()
            local_env[pname] = val

        try:
            for stmt in fn.body:
                if isinstance(stmt, ImportStmt):
                    self._apply_import(stmt, local_env)
                elif isinstance(stmt, ReturnStmt):
                    raise _ReturnSignal(self.eval_expr(stmt.expr, local_env))
                elif isinstance(stmt, ExprStmt):
                    self.eval_expr(stmt.expr, local_env)
                elif isinstance(stmt, VarDeclStmt):
                    local_env[stmt.name] = self.eval_expr(stmt.value_expr, local_env)
                elif isinstance(stmt, AssignStmt):
                    val = self.eval_expr(stmt.value_expr, local_env)
                    if stmt.op == "=":
                        local_env[stmt.target] = val
                    elif stmt.op == "+=":
                        local_env[stmt.target] += val
                    elif stmt.op == "-=":
                        local_env[stmt.target] -= val
        except _ReturnSignal as ret:
            return ret.value
        return None


def run_source(source: str, entry: str = "main") -> Any:
    mod = parse_program(source)
    interp = WhisperInterpreter(mod)
    return interp.call(entry, [])
